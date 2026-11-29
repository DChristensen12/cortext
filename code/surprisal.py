import gc
from functools import partial

import h5py
import mne
import numpy as np
import pandas as pd
import statsmodels.api as sm
from mne.stats import linear_regression_raw
from mne_bids import BIDSPath
from scipy.io import wavfile
from scipy.stats import zscore

from audioxcorr import preprocess_audio
from encoding import get_features
from prediction import get_word_info, matched_sample

# covariates for the epoch analysis, the neighbor terms cover responses to nearby
# words that overlap in time
COVARIATES = [
    "zipf",
    "duration",
    "loudness",
    "gap_next",
    "surprisal_prev",
    "surprisal_next",
    "surprisal_next2",
]

# the overlap-corrected model handles neighbors itself
RERP_COVARIATES = ["entropy", "zipf", "duration", "loudness"]


def get_surprisal_info(
    stimuli_root: str,
    modelname: str,
    df: pd.DataFrame,
    audio_env: np.ndarray,
    sfreq: int,
) -> pd.DataFrame:

    tokens = pd.read_csv(
        f"{stimuli_root}/{modelname}/transcript.tsv", sep="\t", index_col=0
    )

    # punctuation tokens aren't heard, so they don't add to a word's surprisal
    punct = tokens.hftoken.astype(str).str.fullmatch(r"Ġ?[^\w\sĠ]+")
    tokens["surprisal"] = -np.log2(tokens.true_prob).where(~punct, 0)

    by_word = tokens.groupby("word_idx")
    df["surprisal"] = by_word.surprisal.sum().loc[df.index]
    df["entropy"] = by_word.entropy.first().loc[df.index] / np.log(2)  # nats to bits

    # mean audio envelope while the word is spoken
    bounds = (df[["start", "end"]] * sfreq).astype(int).to_numpy()
    df["loudness"] = [audio_env[a:b].mean() for a, b in bounds]

    # neighbors in story order
    df["surprisal_prev"] = df.surprisal.shift(1)
    df["surprisal_next"] = df.surprisal.shift(-1)
    df["surprisal_next2"] = df.surprisal.shift(-2)
    df["gap_next"] = df.start.shift(-1) - df.start

    return df


def design(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    # edge words have no neighbor, they get the mean, which is 0 after scaling
    Z = df[columns].fillna(df[columns].mean())
    Z = (Z - Z.mean()) / Z.std()
    return np.column_stack([np.ones(len(Z)), Z.to_numpy()]).astype(np.float32)


def residualize(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    # remove what the covariates explain, then scale each column to unit length
    coef, *_ = np.linalg.lstsq(Z, A, rcond=None)
    A = A - Z @ coef
    return A / np.linalg.norm(A, axis=0)


def partial_r(Y: np.ndarray, Z: np.ndarray, x: np.ndarray, offsets: np.ndarray):

    Y_res = residualize(Y, Z)
    x_res = residualize(x.astype(np.float32), Z)

    # both sides are centered and unit length, so a dot product is a correlation
    observed = x_res @ Y_res
    null = np.stack([np.roll(x_res, offset) @ Y_res for offset in offsets])

    return observed, null


def main(
    bids_root: str,
    stimuli_root: str,
    out_dir: str,
    subject: str,
    band: str,
    modelname: str,
    layer: int,
    tmin: float,
    tmax: float,
    chunk_size: int,
    n_iters: int,
    n_shifts: int,
    n_draws: int,
    min_shift: int,
    n_rerp_shifts: int,
    rerp_sfreq: int,
    seed: int,
    overwrite: bool,
):

    df, _ = get_features(stimuli_root, modelname, layer)  # only the word table is used
    df = get_word_info(stimuli_root, modelname, df)
    assert df.predicted.sum() == 1485 and (~df.predicted).sum() == 3651

    audio_sf, audio_wave = wavfile.read(f"{stimuli_root}/podcast.wav")
    if audio_wave.ndim > 1:
        audio_wave = audio_wave[:, 0]  # take the first channel

    desc = modelname if layer is None else f"{modelname}-l{layer}"
    desc = desc.replace("-", ".").replace("_", ".")

    fif_path = BIDSPath(
        root=bids_root,
        subject=subject,
        datatype="ieeg",
        description=band,
        extension=".fif",
    )
    for fif_path in fif_path.match():

        out_path = fif_path.copy().update(
            root=out_dir,
            datatype="surprisal",
            description=desc,
            suffix="result",
            extension=".h5",
            check=False,
        )
        if out_path.fpath.exists() and not overwrite:
            print(f"Skipping {out_path.basename}, already done")
            continue

        print(f"Subject {fif_path.subject}, {modelname}")
        raw = mne.io.read_raw_fif(fif_path, verbose=False)
        raw = raw.pick("ecog", exclude="bads")
        sfreq = int(raw.info["sfreq"])

        # mne stores meters, nilearn plots in mm
        coords = np.vstack([ch["loc"][:3] for ch in raw.info["chs"]]) * 1000

        audio_env = preprocess_audio(audio_wave, audio_sf, sfreq)
        df = get_surprisal_info(stimuli_root, modelname, df, audio_env, sfreq)
        assert (
            abs(df.surprisal.mean() - 6.198) < 1e-3
            and abs(df.surprisal.std() - 5.067) < 1e-3
        )

        events = np.zeros((len(df), 3), dtype=int)
        events[:, 0] = (df.start * sfreq).astype(int)

        # Same chunking as encoding.py, with the zscore from erp.py. Each chunk is
        # also kept at rerp_sfreq for the overlap-corrected model
        print("Epoching data")
        epochs_data, rerp_chunks = [], []
        for i in range(0, len(raw.ch_names), chunk_size):
            chunk = (
                raw.copy()
                .pick(raw.ch_names[i : i + chunk_size])
                .load_data(verbose=False)
            )
            chunk = chunk.apply_function(partial(zscore, axis=1), channel_wise=False)
            epochs = mne.Epochs(
                chunk,
                events,
                tmin=tmin,
                tmax=tmax,
                proj=False,
                baseline=None,
                event_id=None,
                preload=True,
                event_repeated="merge",
                verbose=False,
            )
            epochs = epochs.resample(
                sfreq=32,
                npad="auto",
                method="fft",
                window="hamming",
                n_jobs=-1,
                verbose=False,
            )
            epochs_data.append(epochs.get_data(copy=True))
            rerp_chunks.append(chunk.resample(rerp_sfreq, verbose=False))
            del chunk
        epochs_data = np.concatenate(epochs_data, axis=1)  # words x electrodes x lags
        epochs_shape = epochs_data.shape[1:]
        n_electrodes = epochs_shape[0]
        lags = epochs.times

        Y = epochs_data.reshape(len(epochs_data), -1).astype(np.float32)
        df_sel = df.iloc[epochs.selection].reset_index(drop=True)
        print(f"{len(df_sel)} words after epoching")

        rng = np.random.default_rng(seed)
        rng_null = np.random.default_rng(seed + 1)
        offsets = rng_null.integers(min_shift, len(df_sel) - min_shift, n_shifts)

        # Surprisal after onset and entropy before it, each controlling for the other
        print("Partial correlations")
        Z = design(df_sel, ["entropy", *COVARIATES])
        surprisal_r, surprisal_null = partial_r(
            Y, Z, df_sel.surprisal.to_numpy(), offsets
        )

        # check three columns against statsmodels, where partial r = t / sqrt(t^2 + df)
        for col in [0, Y.shape[1] // 2, Y.shape[1] - 1]:
            X_check = np.column_stack([df_sel.surprisal, Z]).astype(np.float64)
            fit = sm.OLS(Y[:, col].astype(np.float64), X_check).fit()
            t = fit.tvalues[0]
            assert abs(surprisal_r[col] - t / np.sqrt(t**2 + fit.df_resid)) < 1e-5

        Z = design(df_sel, ["surprisal", *COVARIATES])
        entropy_r, entropy_null = partial_r(Y, Z, df_sel.entropy.to_numpy(), offsets)

        # Predicted and unpredicted words, matched as in prediction.py
        print("Word groups")
        erp_pred = np.zeros((n_iters, *epochs_shape), dtype=np.float32)
        erp_unpred = np.zeros_like(erp_pred)
        # iterations x groups x (zipf, duration)
        balance = np.zeros((n_iters, 2, 2), dtype=np.float32)
        for i in range(n_iters):
            pred_idx, unpred_idx = matched_sample(df_sel, rng)
            erp_pred[i] = Y[pred_idx].mean(0).reshape(epochs_shape)
            erp_unpred[i] = Y[unpred_idx].mean(0).reshape(epochs_shape)
            balance[i, 0] = df_sel.loc[pred_idx, ["zipf", "duration"]].mean()
            balance[i, 1] = df_sel.loc[unpred_idx, ["zipf", "duration"]].mean()

        # Label-shift null for the group difference, window columns only to save time
        window = (lags >= 0.2) & (lags < 0.6)
        window_cols = (
            np.arange(n_electrodes)[:, None] * len(lags)
            + np.flatnonzero(window)[None, :]
        ).ravel()
        Y_win = Y[:, window_cols]
        predicted = df_sel.predicted.to_numpy()
        group_null = np.zeros((n_shifts, n_electrodes), dtype=np.float32)
        for s, offset in enumerate(offsets):
            df_shift = df_sel.assign(predicted=np.roll(predicted, offset))
            for d in range(n_draws):
                pred_idx, unpred_idx = matched_sample(df_shift, rng_null)
                diff = Y_win[pred_idx].mean(0) - Y_win[unpred_idx].mean(0)
                group_null[s] += diff.reshape(n_electrodes, -1).mean(-1)
            group_null[s] /= n_draws

        # Overlap-corrected regression, at a rate where no two onsets share a sample
        print("Overlap-corrected regression")
        raw_rerp = rerp_chunks[0].add_channels(rerp_chunks[1:])
        rerp_events = np.zeros((len(df_sel), 3), dtype=int)
        rerp_events[:, 0] = (df_sel.start * rerp_sfreq).astype(int)
        rerp_events[:, 2] = 1
        assert len(np.unique(rerp_events[:, 0])) == len(rerp_events)

        Z = design(df_sel, RERP_COVARIATES)
        covariates = pd.DataFrame(Z[:, 1:], columns=RERP_COVARIATES)
        surprisal_res = residualize(df_sel.surprisal.to_numpy().astype(np.float32), Z)
        surprisal_res *= np.sqrt(len(surprisal_res))  # unit variance

        rerp_names = ["word", "surprisal", *RERP_COVARIATES]
        covariates["surprisal"] = surprisal_res
        rerp = linear_regression_raw(
            raw_rerp,
            rerp_events,
            event_id={"word": 1},
            tmin=-0.5,
            tmax=1.0,
            covariates=covariates,
        )
        rerp_kernels = np.stack([rerp[name].data for name in rerp_names])
        rerp_times = rerp["word"].times

        rerp_null = np.zeros(
            (n_rerp_shifts, n_electrodes, len(rerp_times)), dtype=np.float32
        )
        for s, offset in enumerate(offsets[:n_rerp_shifts]):
            covariates["surprisal"] = np.roll(surprisal_res, offset)
            rerp_null[s] = linear_regression_raw(
                raw_rerp,
                rerp_events,
                event_id={"word": 1},
                tmin=-0.5,
                tmax=1.0,
                covariates=covariates,
            )["surprisal"].data

        out_path.mkdir()
        with h5py.File(out_path, "w") as f:
            f.create_dataset(name="surprisal_r", data=surprisal_r.reshape(epochs_shape))
            f.create_dataset(
                name="surprisal_null", data=surprisal_null.reshape(-1, *epochs_shape)
            )
            f.create_dataset(name="entropy_r", data=entropy_r.reshape(epochs_shape))
            f.create_dataset(
                name="entropy_null", data=entropy_null.reshape(-1, *epochs_shape)
            )
            # iterations x electrodes x lags
            f.create_dataset(name="erp_pred", data=erp_pred)
            f.create_dataset(name="erp_unpred", data=erp_unpred)
            f.create_dataset(name="balance", data=balance)
            f.create_dataset(name="group_null", data=group_null)  # shifts x electrodes
            # terms x electrodes x times, and shifts x electrodes x times
            f.create_dataset(name="rerp_kernels", data=rerp_kernels)
            f.create_dataset(name="rerp_null", data=rerp_null)
            f.create_dataset(name="rerp_times", data=rerp_times)
            f.create_dataset(name="rerp_names", data=np.array(rerp_names, dtype="S"))
            regressors = ["surprisal", "entropy", *COVARIATES]
            f.create_dataset(name="regressors", data=df_sel[regressors].to_numpy())
            f.create_dataset(
                name="regressor_names", data=np.array(regressors, dtype="S")
            )
            f.create_dataset(name="offsets", data=offsets)
            f.create_dataset(name="lags", data=lags)
            f.create_dataset(name="coords", data=coords)
            f.create_dataset(name="ch_names", data=np.array(raw.ch_names, dtype="S"))

        del raw, epochs, epochs_data, Y, Y_win, raw_rerp, rerp_chunks
        gc.collect()


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--bids-root", type=str, default="data/derivatives/ecogprep")
    parser.add_argument("--stimuli-root", type=str, default="data/stimuli")
    parser.add_argument("-o", "--out-dir", type=str, default="results")
    parser.add_argument("-s", "--subject", type=str, default="03")
    parser.add_argument("-b", "--band", type=str, default="highgamma")
    parser.add_argument("-m", "--modelname", type=str, default="gpt2-xl")
    parser.add_argument("-l", "--layer", type=int, default=None)
    parser.add_argument("--tmin", type=float, default=-2)
    parser.add_argument("--tmax", type=float, default=2)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--n-iters", type=int, default=200)
    parser.add_argument("--n-shifts", type=int, default=1000)
    parser.add_argument("--n-draws", type=int, default=20)
    parser.add_argument("--min-shift", type=int, default=100)
    parser.add_argument("--n-rerp-shifts", type=int, default=200)
    parser.add_argument("--rerp-sfreq", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    _args = parser.parse_args()
    main(**vars(_args))

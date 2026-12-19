"""Build a named QAIRT calibration list from 16 kHz mono PCM WAV data."""
from pathlib import Path
import argparse
import numpy as np
import kaldi_native_fbank as k
import soundfile as sf

def feature(x):
    o = k.FbankOptions()
    o.frame_opts.dither = 0
    o.frame_opts.snip_edges = False
    o.frame_opts.window_type = 'hamming'
    o.frame_opts.samp_freq = 16000
    o.mel_opts.num_bins = 80
    fb = k.OnlineFbank(o)
    fb.accept_waveform(16000, (x * 32768).tolist())
    fb.input_finished()
    frames = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
    return np.stack([frames[i:i+7].reshape(-1) for i in range(0,len(frames)-6,6)])

def prepare(audio, dest):
    x, sr = sf.read(audio, dtype="float32")
    if sr != 16000 or x.ndim != 1 or len(x) < 128000:
        raise ValueError("Expected mono 16 kHz WAV, at least 8 seconds")
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    lengths = [133,105,81,68,118,130,124,91,133,107,80,101,98,116,131,133]
    with (dest/"calmask.txt").open("w", newline="\n") as f:
        for i,(n,t) in enumerate(zip(lengths, np.linspace(0,len(x)-128000,24,dtype=int))):
            features = feature(x[t:t+128000])
            if features.shape != (133,560):
                raise ValueError(features.shape)
            features[n:] = 0
            valid = (np.arange(133) < n).astype(np.float32)
            names = []
            for key,v in [("fbank",features),("attention_bias",(valid-1)*120),("frame_mask",valid)]:
                p = dest/f"{key}_{i}.raw"
                v.tofile(p)
                names.append(f"{key}:={p}")
            print(*names,file=f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    prepare(args.wav,args.output)

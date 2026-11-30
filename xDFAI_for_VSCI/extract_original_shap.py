"""
Extract local SHAP explanations (Partition explainer + blur masker, as in the paper) for the frames chosen by
select_videos.py, using the SAME checkpoint, class names and preprocessing that scd-videos used for evaluation.

    python extract_original_shap.py --checkpoint <model_dir>/fm-e000NN.keras \
        --selected_frames shap_work/selection/selected_frames.csv --out_dir shap_work/explanations

CHANGES w.r.t. the original script (see CHANGES.md): paths/model/classes are arguments instead of hard-coded
('models/resnetFull/fm-e00020.keras', 10 output names, `save_dir` never created); only selected frames are explained
(the original looped over the whole test set); the missing writer of image_<i>_pred_outputs.json (needed by the
analysis) is included; frames are loaded with the same function as training/evaluation; the checkpoint's own input size
is used; a parity check compares the model's predictions here with the evaluation CSV; resumable.
SHAP explains the model's behaviour. It does not change or improve its predictions.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import tensorflow as tf

from dataset.qufvd.data_factory import DataFactory
from model_loading import load_checkpoint, input_hw


def make_loader(height, width):
    loader = DataFactory.__new__(DataFactory)  # reuse the exact crop/orientation code of training + evaluation
    loader.img_height, loader.img_width, loader.random_crop = height, width, False
    return lambda path: loader._load_img(tf.constant(str(path)), training=False).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--selected_frames', type=Path, required=True)
    ap.add_argument('--class_names', type=Path, default=None, help='default: class_names.json next to the checkpoint')
    ap.add_argument('--out_dir', type=Path, required=True, help='explanations; predictions go to <out_dir>/../model_outputs')
    ap.add_argument('--max_evals', type=int, default=500)
    ap.add_argument('--batch_size', type=int, default=20, help='masked inputs per forward pass (lower it if GPU OOM)')
    ap.add_argument('--chunk', type=int, default=1, help='frames explained per call')
    ap.add_argument('--blur_kernel', type=str, default=None, help='"kx,ky"; default = "H,W" like the paper (480,800)')
    ap.add_argument('--save_all_classes', action='store_true',
                    help='store the full (H,W,3,num_classes) tensor (about 12 MB per 224x224 frame, 20 classes). '
                         'Default stores only the true-class slice that the analysis uses.')
    ap.add_argument('--limit_frames', type=int, default=-1, help='debug: stop after this many frames')
    ap.add_argument('--skip_parity_check', action='store_true')
    a = ap.parse_args()

    model = load_checkpoint(a.checkpoint)
    H, W = input_hw(model)
    names_path = a.class_names or a.checkpoint.parent / 'class_names.json'
    class_names = json.loads(Path(names_path).read_text())['class_names']
    n_out = model.output_shape[-1]
    if n_out != len(class_names):
        raise SystemExit(f'Model has {n_out} outputs but class_names has {len(class_names)} entries ({names_path}).')
    print(f'Model input {H}x{W}, {n_out} classes. Keras {tf.keras.__version__}')

    sel = pd.read_csv(a.selected_frames)
    if a.limit_frames > 0:
        sel = sel.head(a.limit_frames)
    load = make_loader(H, W)

    def f(x):
        return model(x, training=False).numpy()

    # ---- parity: does THIS model reproduce the predictions that evaluation wrote for these frames?
    if not a.skip_parity_check:
        probe = sel.sample(n=min(16, len(sel)), random_state=0)
        pred = f(np.stack([load(p) for p in probe['file']])).argmax(1)
        agree = float((pred == probe['frame_pred'].to_numpy()).mean())
        print(f'Parity check (model here vs. evaluation CSV): {agree:.0%} of {len(probe)} frames agree')
        if agree < 0.8:
            raise SystemExit('Predictions differ from the evaluation CSV. Wrong checkpoint, different input size/preprocessing '
                             'or a Keras version problem. Do not interpret SHAP results of this model; see README troubleshooting.')

    blur = a.blur_kernel or f'{H},{W}'
    masker = shap.maskers.Image(f'blur({blur})', (H, W, 3))
    explainer = shap.Explainer(f, masker, output_names=class_names)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = a.out_dir.parent / 'model_outputs'
    pred_dir.mkdir(parents=True, exist_ok=True)

    rows = list(sel.itertuples(index=False))
    t0, done = time.time(), 0
    for count, start in enumerate(range(0, len(rows), a.chunk)):
        chunk = rows[start:start + a.chunk]
        todo = [(i, r) for i, r in enumerate(chunk) if not (a.out_dir / f'image_{count}_{i}_shap_main_info.json').exists()]
        if not todo:
            continue
        sample = np.stack([load(r.file) for _, r in todo])
        shap_values = explainer(sample, max_evals=a.max_evals, batch_size=a.batch_size)
        outputs = f(sample)
        for k, (i, r) in enumerate(todo):
            sv = shap_values[k]
            vals = np.asarray(sv.values)  # (H, W, 3, num_classes)
            if not a.save_all_classes:
                vals = vals[..., int(r.true_label)]
            np.save(a.out_dir / f'image_{count}_{i}_shaps.npy', vals.astype(np.float32))
            np.save(a.out_dir / f'image_{count}_{i}_input.npy', sample[k])
            info = {'true_label': int(r.true_label), 'pred_label': int(outputs[k].argmax()),
                    'file_name': str(r.file), 'video_id': r.video_id, 'class_name': r.class_name,
                    'values_layout': 'all_classes' if a.save_all_classes else 'true_class_only',
                    'base_values': np.asarray(sv.base_values).tolist(), 'output_names': list(class_names)}
            with open(a.out_dir / f'image_{count}_{i}_shap_main_info.json', 'w') as fh:
                json.dump(info, fh)
            with open(pred_dir / f'image_{count}_{i}_pred_outputs.json', 'w') as fh:
                json.dump({'model_outputs': outputs[k].tolist()}, fh)
            done += 1
        el = time.time() - t0
        print(f'[{start + len(chunk)}/{len(rows)}] {el / max(done, 1):.1f} s/frame, ETA {(len(rows) - start - len(chunk)) * el / max(done, 1) / 60:.1f} min',
              flush=True)
    print(f'Done. Explanations: {a.out_dir}\nModel outputs: {pred_dir}')


if __name__ == '__main__':
    main()

"""
Step 0 of the SHAP workflow: choose WHICH test videos to explain, from the predictions of YOUR trained model.

The original repository shipped `videos_to_consider.xlsx` (53 videos of the authors' own 10-class models, with their
predictions). That file cannot describe a different model, so this script builds the equivalent selection from the
frame/video prediction CSVs that scd-videos/run_evaluate.py wrote for your checkpoint:

    python select_videos.py --frame_csv <...>/frames/fm-e000NN_F_predictions.csv \
                            --video_csv <...>/videos/fm-e000NN_V_predictions.csv \
                            --class_names <model_dir>/class_names.json \
                            --out shap_work/selection --correct_per_class 1 --incorrect_per_class 1

Outputs: selected_videos.csv (one row per video) and selected_frames.csv (one row per frame, with file path).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from dataset.qufvd.frame_selection import video_id_from_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frame_csv', type=Path, required=True)
    ap.add_argument('--video_csv', type=Path, required=True)
    ap.add_argument('--class_names', type=Path, required=True, help='class_names.json written by training')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--correct_per_class', type=int, default=1)
    ap.add_argument('--incorrect_per_class', type=int, default=1)
    ap.add_argument('--classes', type=int, nargs='*', default=None, help='restrict to these class indices')
    a = ap.parse_args()

    names = json.loads(a.class_names.read_text())['class_names']
    fr = pd.read_csv(a.frame_csv)
    vd = pd.read_csv(a.video_csv)
    fr['video_id'] = fr['File'].map(video_id_from_path)

    vd = vd.rename(columns={'filename': 'video_id', 'top1_class': 'video_pred', 'true_class': 'true_label'})
    vd['video_correct'] = (vd['true_label'] == vd['video_pred']).astype(int)
    vd = vd.sort_values(['true_label', 'video_id'])
    if a.classes is not None:
        vd = vd[vd['true_label'].isin(a.classes)]

    chosen = []
    for c, g in vd.groupby('true_label'):
        chosen.append(g[g.video_correct == 1].head(a.correct_per_class))
        chosen.append(g[g.video_correct == 0].head(a.incorrect_per_class))
    sel = pd.concat(chosen).sort_values(['true_label', 'video_correct', 'video_id'], ascending=[True, False, True])
    sel['class_name'] = [names[int(i)] for i in sel['true_label']]
    sel = sel[['video_id', 'true_label', 'class_name', 'video_pred', 'video_correct', 'n_frames_for_prediction']]

    key = set(zip(sel['video_id'], sel['true_label']))
    fsel = fr[[(v, t) in key for v, t in zip(fr['video_id'], fr['True Label'])]].copy()
    fsel = fsel.rename(columns={'File': 'file', 'True Label': 'true_label', 'Predicted Label': 'frame_pred'})
    fsel = fsel.merge(sel[['video_id', 'true_label', 'video_pred', 'video_correct', 'class_name']],
                      on=['video_id', 'true_label'])
    fsel = fsel[['file', 'video_id', 'true_label', 'class_name', 'frame_pred', 'video_pred', 'video_correct']]
    fsel = fsel.sort_values(['true_label', 'video_id', 'file']).reset_index(drop=True)

    a.out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(a.out / 'selected_videos.csv', index=False)
    fsel.to_csv(a.out / 'selected_frames.csv', index=False)
    print(f'{len(sel)} videos / {len(fsel)} frames selected '
          f'({int(sel.video_correct.sum())} correct, {int((1 - sel.video_correct).sum())} incorrect videos)')
    print(f'Wrote {a.out / "selected_videos.csv"} and {a.out / "selected_frames.csv"}')


if __name__ == '__main__':
    main()

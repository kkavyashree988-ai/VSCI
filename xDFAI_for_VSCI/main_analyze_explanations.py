"""
xDFAI analysis of SHAP explanations (additive error, variance, top-k spatial consistency, content dependence).
Same analysis as the original main_analyze_explanations.py (paper Section 4.5), but

  * works for ANY number of classes / ANY of your models: classes and the correct/incorrect video split come from
    selected_videos.csv (select_videos.py) instead of the hard-coded 10 DEVICE_NAMES + the authors' videos_to_consider.xlsx;
  * all paths are arguments; k defaults to 25% of the frame pixels (paper: 96,000 = 25% of 480x800), i.e. 12,544 for 224x224;
  * figures are saved as PNG files (no blocking plt.show()); Excel files are written as .xlsx (the original wrote '.xslx');
  * plots that need both correct and incorrect videos are skipped for classes that do not have both.

    python main_analyze_explanations.py --shap_dir shap_work/explanations --model_outputs_dir shap_work/model_outputs \
        --selected_videos shap_work/selection/selected_videos.csv --out_dir shap_work/analysis
"""
import argparse
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from SHAP_explanations_verifier import SHAPExplanationVerifier
from SHAP_variance_analyzer import SHAPVarianceAnalyzer
from content_dependency_analyzer import ContentDependecyAnalyzer
from helpers import load_selected_videos, load_shap_results_generic, prepare_explanations_SHAPVarianceAnalyzer
from SHAP_explanation_setup import SHAPExplanationsExtraction
from topK_SHAP_analyzer import TopKSHAPAnalyzer
from topK_SHAP_concistency_analyzer import SHAPTopKConsistencyAnalyzer


def install_figure_saver(fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    counter = {'n': 0}

    def save_and_close(*args, **kwargs):
        counter['n'] += 1
        path = fig_dir / f'figure_{counter["n"]:03d}.png'
        plt.gcf().savefig(path, dpi=150, bbox_inches='tight')
        plt.close('all')
        print(f'  figure saved: {path}')
    plt.show = save_and_close


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shap_dir', type=Path, required=True)
    ap.add_argument('--model_outputs_dir', type=Path, required=True)
    ap.add_argument('--selected_videos', type=Path, required=True)
    ap.add_argument('--out_dir', type=Path, required=True)
    ap.add_argument('--k', type=int, default=None, help='top-k pixels; default = 25%% of H*W')
    ap.add_argument('--plot_classes', type=int, default=3, help='number of classes for which mask figures are drawn')
    ap.add_argument('--skip_content_dependency', action='store_true')
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    install_figure_saver(a.out_dir / 'figures')

    video_categorization, class_order = load_selected_videos(a.selected_videos)
    grouped = load_shap_results_generic(a.shap_dir, a.model_outputs_dir)
    classes = [c for c in class_order if c in grouped]
    if not classes:
        raise SystemExit('No explanations found that match selected_videos.csv. Did extract_original_shap.py finish?')
    first = next(iter(next(iter(grouped[classes[0]].values()))))[0]
    H, W = first.values.shape[:2]
    k = a.k or int(round(0.25 * H * W))
    print(f'{len(classes)} classes, frame {H}x{W}, k = {k}')

    by_class, by_class_correct, by_class_incorrect = {}, {}, {}
    for c in classes:
        correct = set(video_categorization[c]['correct_videos'])
        by_class[c] = grouped[c]
        by_class_correct[c] = {v: fr for v, fr in grouped[c].items() if v in correct}
        by_class_incorrect[c] = {v: fr for v, fr in grouped[c].items() if v not in correct}

    extractor = SHAPExplanationsExtraction(by_class)
    extracted = extractor.process()

    print('======= Analysis of additive errors (AE) ==========')
    verifier = SHAPExplanationVerifier(1e-6)
    for c in classes:
        verifier.summarize(extracted, c)
    verifier.plot_ae_histograms_row_new()
    verifier.plot_ae_box_bar_combination()
    verifier.save_ae_nae_to_excel(verifier.results, output_path=str(a.out_dir / 'additive_error_summary.xlsx'))

    print('======= Analysis of SHAP variance ==========')
    video_rec, device_rec = [], []
    for c in classes:
        for video in extracted['local'][c].keys():
            frames, g_mean, g_med = prepare_explanations_SHAPVarianceAnalyzer(extracted, device=c, video_name=video)
            video_rec.append({'class': c, 'video': video,
                              'mean_variance': SHAPVarianceAnalyzer(frames, g_mean).compute_variance(),
                              'median_variance': SHAPVarianceAnalyzer(frames, g_med).compute_variance()})
        frames, g_mean, g_med = prepare_explanations_SHAPVarianceAnalyzer(extracted, device=c, video_name=None)
        device_rec.append({'class': c, 'mean_variance': SHAPVarianceAnalyzer(frames, g_mean).compute_variance(),
                           'median_variance': SHAPVarianceAnalyzer(frames, g_med).compute_variance()})
    with pd.ExcelWriter(a.out_dir / 'SHAP_variance_summary.xlsx') as w:
        pd.DataFrame(video_rec).to_excel(w, sheet_name='video_variance', index=False)
        pd.DataFrame(device_rec).to_excel(w, sheet_name='device_variance', index=False)

    print('======= Analysis of top-k masks ==========')
    ex_correct_only = extractor.process_correct_SHAPs_only()
    ex_correct = SHAPExplanationsExtraction(by_class_correct).process()
    ex_incorrect = SHAPExplanationsExtraction(by_class_incorrect).process()
    topk = TopKSHAPAnalyzer(k=k)
    ref_masks = topk.process_correct_only_explanations_dict(ex_correct_only)
    ref_masks_all = topk.process_explanation_dict(ex_correct)
    masks_correct = topk.process_explanation_dict(ex_correct)
    masks_incorrect = topk.process_explanation_dict(ex_incorrect)

    plotted = 0
    for c in classes:
        if plotted >= a.plot_classes:
            break
        if by_class_correct[c] and by_class_incorrect[c] and c in ref_masks['device_mean']:
            try:
                topk.plot_device_reference_masks(ref_masks, device=c, text=f'Correct Only - {c}')
                topk.plot_device_reference_masks(ref_masks_all, device=c, text=f'All SHAPs - {c}')
                topk.plot_correct_video_masks(masks_correct, device=c)
                topk.plot_incorrect_video_masks(masks_incorrect, device=c)
                plotted += 1
            except Exception as e:  # a figure must not abort the numerical analysis
                print(f'  (mask figures for {c} skipped: {type(e).__name__}: {e})')
    topk.save_all_masks(masks_correct, base_dir=str(a.out_dir / 'all_correct_videos_masks'))
    topk.save_all_masks(masks_incorrect, base_dir=str(a.out_dir / 'all_incorrect_videos_masks'))
    topk.save_correct_only_masks(ref_masks, base_dir=str(a.out_dir / 'all_reference_correct_only_masks'))
    topk.save_correct_only_masks(ref_masks_all, base_dir=str(a.out_dir / 'all_reference_masks_all'))

    print('======= Top-k spatial consistency ==========')
    cons = SHAPTopKConsistencyAnalyzer(k=k, batch_size=300)
    cons.save_analysis_to_excel(cons.analyze_mean_aggregation(extracted), output_path=str(a.out_dir / 'top_k_mean_summary.xlsx'))
    cons.save_analysis_to_excel(cons.analyze_median_aggregation(extracted), output_path=str(a.out_dir / 'top_k_median_summary.xlsx'))

    if not a.skip_content_dependency:
        print('======= Content dependence ==========')
        with_frames = extractor.process_extracting_original_frame_data()
        cd = ContentDependecyAnalyzer(k=k)
        cd.save_content_dependence_results_to_excel(cd.analyze(with_frames),
                                                    output_path=str(a.out_dir / 'content_dependency_summary.xlsx'))
    print(f'Analysis finished. Results in {a.out_dir}')


if __name__ == '__main__':
    main()

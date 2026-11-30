
import csv
import io
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st

from research_utils import save_research_run


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

PREDICT_SCRIPT = PROJECT_DIR / "predict_my_video.py"
SHAP_SCRIPT = PROJECT_DIR / "explain_shap.py"

MODEL_PATH = (
    PROJECT_DIR
    / "results"
    / "models"
    / "mobile_10camera"
    / "fm-e00001.h5"
)

UPLOAD_DIR = PROJECT_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="VSCI - Video Camera Identification",
    page_icon="🎥",
    layout="wide"
)

st.title("🎥 Video Source Camera Identification")

st.write(
    "Upload a video to identify its likely source camera "
    "using a trained MobileNet model and visual explanations."
)

st.info(
    "This application uses your existing prediction script "
    "and trained model. It does not retrain or modify your model."
)


# ============================================================
# PARSE PREDICTION OUTPUT
# ============================================================

def parse_prediction_output(output):

    results = {}

    majority_match = re.search(
        r"Majority-vote camera: (.+)",
        output
    )

    majority_percentage = re.search(
        r"Majority-vote percentage: ([\d.]+%)",
        output
    )

    average_match = re.search(
        r"Average-softmax camera: (.+)",
        output
    )

    average_percentage = re.search(
        r"Average-softmax mean model score: ([\d.]+%)",
        output
    )

    agreement_match = re.search(
        r"Frame agreement percentage: ([\d.]+%)",
        output
    )

    agreeing_match = re.search(
        r"Frames agreeing with majority-vote camera: (\d+)",
        output
    )

    disagreeing_match = re.search(
        r"Frames disagreeing with majority-vote camera: (\d+)",
        output
    )

    if not majority_match or not average_match:
        raise ValueError(
            "Could not parse prediction results. "
            "Please check predict_my_video.py."
        )

    results["majority_camera"] = majority_match.group(1).strip()

    results["majority_percentage"] = (
        majority_percentage.group(1)
        if majority_percentage else "N/A"
    )

    results["average_camera"] = average_match.group(1).strip()

    results["average_percentage"] = (
        average_percentage.group(1)
        if average_percentage else "N/A"
    )

    results["agreement"] = (
        agreement_match.group(1)
        if agreement_match else "N/A"
    )

    results["agreeing"] = (
        int(agreeing_match.group(1))
        if agreeing_match else 0
    )

    results["disagreeing"] = (
        int(disagreeing_match.group(1))
        if disagreeing_match else 0
    )

    # Majority-vote top three

    results["majority_top3"] = []

    if "Majority-vote top 3:" in output:

        section = output.split(
            "Majority-vote top 3:"
        )[1].split(
            "Majority-vote camera:"
        )[0]

        matches = re.findall(
            r"Top \d+: (.+?) \| votes: (\d+) "
            r"\| vote percentage: ([\d.]+%)",
            section
        )

        for camera, votes, percentage in matches:

            results["majority_top3"].append({
                "Camera": camera,
                "Votes": int(votes),
                "Vote percentage": percentage
            })

    # Average-softmax top three

    results["softmax_top3"] = []

    if "Average-softmax top 3:" in output:

        section = output.split(
            "Average-softmax top 3:"
        )[1].split(
            "Average-softmax camera:"
        )[0]

        matches = re.findall(
            r"Top \d+: (.+?) \| mean model score: ([\d.]+%)",
            section
        )

        for camera, percentage in matches:

            results["softmax_top3"].append({
                "Camera": camera,
                "Mean model score": percentage
            })

    # Individual frame predictions

    frame_pattern = re.compile(
        r"^Frame (.+?) \| predicted camera: (.+?) "
        r"\| top-1 softmax score: ([\d.]+%)"
        r"(?: \| DISAGREES.*)?$",
        re.MULTILINE
    )

    results["frames"] = []

    for match in frame_pattern.finditer(output):

        identifier, camera, score = match.groups()

        line = match.group(0)

        results["frames"].append({
            "Frame": identifier,
            "Predicted camera": camera,
            "Top-1 model score": score,
            "Agrees with majority": (
                "No" if "DISAGREES" in line else "Yes"
            )
        })

    return results


# ============================================================
# EXTRACT REPRESENTATIVE FRAMES
# ============================================================

def extract_representative_frames(
    video_path,
    output_dir,
    count=3,
    candidates_per_segment=3,
    prediction_batch_size=2
):
    """Select one confidence/stability-ranked frame per time segment.

    Confidence is the model's top-1 output score. Stability is the
    proportion of candidate frames in the same temporal segment that
    predict the same camera class. Neither is a measured accuracy.
    """

    import cv2
    from PIL import Image
    from models import MobileNet
    from predict_my_video import preprocess_image, CLASS_NAMES

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video.")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise ValueError("Could not determine video frame count.")

        count = max(1, min(int(count), total_frames))
        candidates_per_segment = max(1, int(candidates_per_segment))
        prediction_batch_size = max(1, int(prediction_batch_size))

        # Sample candidate frames separately inside each temporal segment.
        candidates = []
        for segment in range(count):
            segment_start = int(segment * total_frames / count)
            segment_end = int((segment + 1) * total_frames / count) - 1
            segment_end = max(segment_start, segment_end)

            candidate_count = min(
                candidates_per_segment,
                segment_end - segment_start + 1
            )
            frame_indices = np.linspace(
                segment_start,
                segment_end,
                candidate_count,
                dtype=int
            ).tolist()

            for frame_index in sorted(set(frame_indices)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                success, frame_bgr = cap.read()
                if not success:
                    continue

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                with Image.fromarray(frame_rgb) as pil_image:
                    processed = preprocess_image(pil_image).numpy()

                candidates.append({
                    "frame_number": int(frame_index),
                    "segment": int(segment),
                    "image": processed.astype(np.float32, copy=False)
                })

        if not candidates:
            raise ValueError("No candidate frames could be extracted.")

        # Load the same existing checkpoint used by video prediction.
        model = MobileNet(
            global_results_dir=MODEL_PATH.parent.parent.parent,
            model_name="mobile_10camera",
            const_type=None,
            lr=0.001
        ).create_model(
            num_classes=10,
            height=480,
            width=800,
            use_pretrained=False
        )
        model.load_weights(str(MODEL_PATH))

        candidate_batch = np.stack(
            [item["image"] for item in candidates]
        ).astype(np.float32, copy=False)

        predictions = model.predict(
            candidate_batch,
            batch_size=prediction_batch_size,
            verbose=0
        )

        if predictions.ndim != 2 or predictions.shape[1] != len(CLASS_NAMES):
            raise ValueError(
                "Unexpected model output shape during frame selection: "
                f"{predictions.shape}"
            )

        predicted_classes = np.argmax(predictions, axis=1)
        confidences = np.max(predictions, axis=1)

        # One candidate is selected from each temporal segment.
        selected = []
        for segment in range(count):
            segment_positions = [
                idx for idx, item in enumerate(candidates)
                if item["segment"] == segment
            ]
            if not segment_positions:
                continue

            segment_classes = predicted_classes[segment_positions]
            ranked_candidates = []

            for candidate_position in segment_positions:
                predicted_index = int(predicted_classes[candidate_position])
                confidence = float(confidences[candidate_position])
                stability = float(np.mean(segment_classes == predicted_index))
                selection_score = 0.70 * confidence + 0.30 * stability

                ranked_candidates.append({
                    "candidate_position": candidate_position,
                    "confidence": confidence,
                    "stability": stability,
                    "selection_score": float(selection_score),
                    "camera": CLASS_NAMES[predicted_index]
                })

            best = max(
                ranked_candidates,
                key=lambda item: item["selection_score"]
            )
            candidate = candidates[best["candidate_position"]]

            # Re-read and save the original-resolution video frame.
            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(candidate["frame_number"])
            )
            success, original_frame = cap.read()
            if not success:
                continue

            position = len(selected) + 1
            frame_path = output_dir / f"representative_{position}.jpg"
            if not cv2.imwrite(str(frame_path), original_frame):
                raise ValueError(
                    f"Could not save representative frame {position}."
                )

            selected.append({
                "frame_number": candidate["frame_number"],
                "total_frames": total_frames,
                "path": frame_path,
                "camera": best["camera"],
                "confidence": best["confidence"],
                "stability": best["stability"],
                "selection_score": best["selection_score"]
            })

        del model

        if not selected:
            raise ValueError("No representative frames were selected.")

        return selected

    finally:
        cap.release()


# ============================================================
# GENERATE FAST OR DETAILED EXPLANATION
# ============================================================

def generate_explanation(
    image_path,
    output_path,
    mode="fast"
):

    if not SHAP_SCRIPT.exists():
        raise FileNotFoundError(
            "explain_shap.py was not found."
        )

    command = [
        sys.executable,
        str(SHAP_SCRIPT),
        "--image",
        str(image_path),
        "--model",
        str(MODEL_PATH),
        "--mode",
        mode,
        "--batch_size",
        "1",
        "--output",
        str(output_path)
    ]

    if mode == "detailed":

        command.extend([
            "--max_evals",
            "100",
            "--random_trials",
            "10"
        ])

    timeout = (
        900 if mode == "detailed"
        else 300
    )

    process = subprocess.run(
        command,
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        timeout=timeout
    )

    combined_output = (
        process.stdout + "\n" + process.stderr
    )

    if process.returncode != 0:

        raise RuntimeError(
            combined_output[-5000:]
            or "Explanation generation failed."
        )

    if not output_path.exists():
        raise RuntimeError(
            "Explanation image was not created."
        )

    prediction_match = re.search(
        r"Predicted camera:\s*(.+)",
        combined_output
    )

    predicted_camera = (
        prediction_match.group(1).strip()
        if prediction_match
        else "Not available"
    )

    faithfulness_report = None

    if mode == "detailed":

        report_path = output_path.with_name(
            output_path.stem
            + "_faithfulness.json"
        )

        if not report_path.exists():
            raise RuntimeError(
                "SHAP faithfulness report was not created."
            )

        with open(
            report_path,
            "r",
            encoding="utf-8"
        ) as file:

            faithfulness_report = json.load(file)

    return {
        "image": output_path.read_bytes(),
        "prediction": predicted_camera,
        "faithfulness": faithfulness_report,
        "terminal_output": combined_output[-5000:]
    }


# ============================================================
# GENERATE EXPLANATIONS FOR MULTIPLE FRAMES
# USING ONE MODEL-LOADING PROCESS
# ============================================================

def generate_explanations(
    frame_paths,
    output_paths,
    mode="fast"
):

    if len(frame_paths) == 0:
        return []

    if len(frame_paths) != len(output_paths):
        raise ValueError(
            "Frame paths and output paths must have equal lengths."
        )

    command = [
        sys.executable,
        str(SHAP_SCRIPT),
        "--images",
        *[str(item) for item in frame_paths],
        "--outputs",
        *[str(item) for item in output_paths],
        "--model",
        str(MODEL_PATH),
        "--mode",
        mode,
        "--batch_size",
        "1"
    ]

    if mode == "detailed":
        command.extend([
            "--max_evals",
            "100",
            "--random_trials",
            "10"
        ])

    # Preserve the previous per-frame timeout allowance.
    timeout_per_frame = 900 if mode == "detailed" else 300
    timeout = timeout_per_frame * len(frame_paths)

    process = subprocess.run(
        command,
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        timeout=timeout
    )

    combined_output = (
        process.stdout + "\\n" + process.stderr
    )

    if process.returncode != 0:
        raise RuntimeError(
            combined_output[-5000:]
            or "Batch explanation generation failed."
        )

    for output_path in output_paths:
        if not Path(output_path).exists():
            raise RuntimeError(
                f"Explanation image was not created: {output_path}"
            )

    predictions = re.findall(
        r"Predicted camera:\s*(.+)",
        combined_output
    )

    if len(predictions) != len(frame_paths):
        raise RuntimeError(
            "Could not read a prediction for every representative frame. "
            + combined_output[-3000:]
        )

    results = []

    for output_path, predicted_camera in zip(
        output_paths,
        predictions
    ):

        output_path = Path(output_path)

        faithfulness_report = None

        if mode == "detailed":

            report_path = output_path.with_name(
                output_path.stem + "_faithfulness.json"
            )

            if not report_path.exists():
                raise RuntimeError(
                    f"Faithfulness report was not created: {report_path}"
                )

            with open(
                report_path,
                "r",
                encoding="utf-8"
            ) as file:
                faithfulness_report = json.load(file)

        results.append({
            "image": output_path.read_bytes(),
            "prediction": predicted_camera.strip(),
            "faithfulness": faithfulness_report,
            "terminal_output": combined_output[-5000:]
        })

    return results


# ============================================================
# DISPLAY FAITHFULNESS REPORT
# ============================================================

def display_faithfulness(report, frame_position):

    if not report:
        return

    st.subheader("SHAP Faithfulness Evaluation")

    st.write(
        "This test compares the change in the predicted "
        "camera-class score after masking important SHAP "
        "regions against random-region masking."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Original target-class score",
            f"{report['original_target_score']:.4f}"
        )

    with col2:

        st.metric(
            "Score after SHAP masking",
            f"{report['shap_masked_score']:.4f}"
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "SHAP score drop",
            f"{report['shap_score_drop']:.4f}"
        )

    with col2:

        st.metric(
            "Random average score drop",
            f"{report['random_mean_score_drop']:.4f}"
        )

    with col3:

        st.metric(
            "SHAP advantage",
            f"{report['shap_advantage_over_random']:.4f}"
        )

    st.write(
        f"Random masking standard deviation: "
        f"{report['random_std_score_drop']:.4f}"
    )

    st.write(
        f"Number of random trials: "
        f"{report['random_trials']}"
    )

    st.write(
        f"Masked image area: "
        f"{report['masked_area_fraction'] * 100:.0f}%"
    )

    st.info(
        report["conclusion"]
    )

    st.caption(
        "This is a perturbation-based faithfulness result "
        "for this particular frame and predicted class. "
        "It does not establish faithfulness across the "
        "entire video dataset."
    )

    report_json = json.dumps(
        report,
        indent=4
    )

    st.download_button(
        "Download faithfulness report",
        data=report_json,
        file_name="shap_faithfulness_report.json",
        mime="application/json",
        key=f"download_faithfulness_{frame_position}"
    )


# ============================================================
# VIDEO UPLOAD
# ============================================================

st.subheader("1. Upload your video")

uploaded_file = st.file_uploader(
    "Choose a video file",
    type=[
        "mp4",
        "avi",
        "mov",
        "mkv",
        "mpeg",
        "mpg"
    ]
)


if uploaded_file is not None:

    st.success(
        f"Video uploaded successfully: {uploaded_file.name}"
    )

    video_bytes = uploaded_file.getvalue()

    st.video(video_bytes)

    st.caption(
        f"Video size: "
        f"{len(video_bytes) / (1024 * 1024):.2f} MB"
    )

    st.divider()

    # ========================================================
    # PREDICTION SETTINGS
    # ========================================================

    st.subheader("2. Prediction settings")

    col1, col2 = st.columns(2)

    with col1:

        frame_limit = st.number_input(
            "Number of frames to analyse",
            min_value=1,
            max_value=10000,
            value=100,
            step=10
        )

    with col2:

        batch_size = st.number_input(
            "Prediction batch size",
            min_value=1,
            max_value=16,
            value=2,
            step=1
        )

    st.caption(
        "The predictor samples frames across the video "
        "for camera classification."
    )

    # ========================================================
    # EXPLANATION SETTINGS
    # ========================================================

    st.divider()

    st.subheader("3. Explanation settings")

    explanation_mode = st.radio(
        "Choose explanation method",
        options=["fast", "detailed"],
        format_func=lambda value: (
            "Fast - Grad-CAM"
            if value == "fast"
            else "Detailed - SHAP + Faithfulness"
        ),
        horizontal=True,
        index=0,
        key="explanation_mode"
    )

    if explanation_mode == "fast":

        st.info(
            "Fast mode uses Grad-CAM to generate a visual "
            "explanation with lower computational cost. "
            "It does not run the SHAP faithfulness test."
        )

    else:

        st.warning(
            "Detailed mode runs SHAP and compares important-region "
            "masking against random masking. It takes longer, "

        )

    representative_count = st.selectbox(
        "Number of representative frames to explain",
        options=[1, 3, 5],
        index=0,
        help=(
            "The video is divided into temporal segments. "
            "One frame is selected from each segment using "
            "model confidence and within-segment prediction agreement."
        )
    )

    st.caption(
        "One representative frame is selected from each temporal segment. "
        "Detailed SHAP can take considerably longer for 3 or 5 frames."
    )

    # ========================================================
    # ANALYSE BUTTON
    # ========================================================

    run_prediction = st.button(
        "🚀 Analyse Video",
        type="primary",
        width="stretch"
    )

    # ========================================================
    # RUN PREDICTION AND EXPLANATIONS
    # ========================================================

    if run_prediction:

        if not PREDICT_SCRIPT.exists():

            st.error(
                "predict_my_video.py was not found."
            )
            st.stop()

        if not SHAP_SCRIPT.exists():

            st.error(
                "explain_shap.py was not found."
            )
            st.stop()

        if not MODEL_PATH.exists():

            st.error(
                f"Model checkpoint not found: {MODEL_PATH}"
            )
            st.stop()

        suffix = (
            Path(uploaded_file.name).suffix.lower()
            or ".mp4"
        )

        # Clear old results

        result_keys = [
            "vsci_results",
            "vsci_filename",
            "explanation_results",
            "explanation_error",
            "explanation_mode_used",
            "representative_count_used",
            "prediction_elapsed",
            "selection_elapsed",
            "explanation_elapsed"
        ]

        for key in result_keys:
            st.session_state.pop(key, None)

        st.session_state["explanation_results"] = []

        # Keep temporary files available while processing

        with tempfile.TemporaryDirectory(
            dir=UPLOAD_DIR
        ) as temporary_directory:

            temp_dir = Path(temporary_directory)

            video_path = (
                temp_dir / f"uploaded_video{suffix}"
            )

            video_path.write_bytes(video_bytes)

            # ------------------------------------------------
            # VIDEO PREDICTION
            # ------------------------------------------------

            prediction_command = [
                sys.executable,
                str(PREDICT_SCRIPT),
                str(video_path),
                "--frames",
                str(int(frame_limit)),
                "--batch_size",
                str(int(batch_size)),
                "--model",
                str(MODEL_PATH)
            ]

            try:

                prediction_start_time = time.perf_counter()

                with st.spinner(
                    "Predicting source camera from sampled video frames..."
                ):

                    prediction_process = subprocess.run(
                        prediction_command,
                        cwd=str(PROJECT_DIR),
                        capture_output=True,
                        text=True,
                        timeout=1800
                    )

                prediction_elapsed = time.perf_counter() - prediction_start_time
                st.session_state["prediction_elapsed"] = prediction_elapsed

                prediction_output = (
                    prediction_process.stdout
                    + "\n"
                    + prediction_process.stderr
                )

                if prediction_process.returncode != 0:

                    st.error(
                        "Video prediction failed."
                    )

                    with st.expander(
                        "Show prediction error"
                    ):

                        st.code(
                            prediction_output,
                            language="text"
                        )

                    st.stop()

                results = parse_prediction_output(
                    prediction_output
                )

                st.session_state["vsci_results"] = results

                st.session_state["vsci_filename"] = (
                    uploaded_file.name
                )

            except subprocess.TimeoutExpired:

                st.error(
                    "Video prediction exceeded the "
                    "30-minute time limit."
                )
                st.stop()

            except Exception as exc:

                st.error(
                    f"Prediction error: {exc}"
                )
                st.stop()

            # ------------------------------------------------
            # EXTRACT REPRESENTATIVE FRAMES
            # ------------------------------------------------

            try:

                selection_start_time = time.perf_counter()

                with st.spinner(
                    "Selecting representative frames using model confidence and temporal agreement..."
                ):

                    representative_frames = (
                        extract_representative_frames(
                            video_path,
                            temp_dir / "representative_frames",
                            count=representative_count,
                            candidates_per_segment=3,
                            prediction_batch_size=int(batch_size)
                        )
                    )

                selection_elapsed = time.perf_counter() - selection_start_time
                st.session_state["selection_elapsed"] = selection_elapsed

            except Exception as exc:

                st.session_state["explanation_error"] = (
                    f"Representative frame extraction failed: {exc}"
                )

                representative_frames = []

            # ------------------------------------------------
            # EXPLAIN ALL REPRESENTATIVE FRAMES IN ONE PROCESS
            # ------------------------------------------------

            explanation_results = []
            explanation_start_time = time.perf_counter()

            if representative_frames:

                frame_paths = [
                    frame_info["path"]
                    for frame_info in representative_frames
                ]

                explanation_paths = [
                    temp_dir / f"explanation_frame_{position}.png"
                    for position in range(1, len(representative_frames) + 1)
                ]

                try:

                    with st.spinner(
                        f"Generating {explanation_mode.upper()} explanations "
                        f"for {len(representative_frames)} representative "
                        f"frames using one loaded model..."
                    ):

                        batch_explanations = generate_explanations(
                            frame_paths,
                            explanation_paths,
                            mode=explanation_mode
                        )

                    for position, (frame_info, explanation) in enumerate(
                        zip(representative_frames, batch_explanations),
                        start=1
                    ):

                        frame_path = frame_info["path"]

                        explanation_results.append({
                            "position": position,
                            "frame_number": frame_info["frame_number"],
                            "total_frames": frame_info["total_frames"],
                            "camera": frame_info["camera"],
                            "confidence": frame_info["confidence"],
                            "stability": frame_info["stability"],
                            "selection_score": frame_info["selection_score"],
                            "frame_image": frame_path.read_bytes(),
                            "explanation_image": explanation["image"],
                            "prediction": explanation["prediction"],
                            "faithfulness": explanation["faithfulness"]
                        })

                except subprocess.TimeoutExpired:

                    st.session_state["explanation_error"] = (
                        "Batch explanation exceeded its time limit."
                    )

                except Exception as exc:

                    st.session_state["explanation_error"] = (
                        f"Batch explanation failed: {exc}"
                    )

            explanation_elapsed = time.perf_counter() - explanation_start_time
            st.session_state["explanation_elapsed"] = explanation_elapsed

            st.session_state["explanation_results"] = (
                explanation_results
            )

            st.session_state["explanation_mode_used"] = (
                explanation_mode
            )

            st.session_state["representative_count_used"] = (
                representative_count
            )

            # ------------------------------------------------
            # PERMANENT RESEARCH OUTPUTS AND BENCHMARK RECORD
            # ------------------------------------------------

            try:
                research_output_dir, research_summary = save_research_run(
                    project_dir=PROJECT_DIR,
                    video_name=uploaded_file.name,
                    mode=explanation_mode,
                    representative_frames=representative_frames,
                    explanation_results=explanation_results,
                    temporary_directory=temp_dir,
                    timings={
                        "prediction": prediction_elapsed,
                        "selection": selection_elapsed,
                        "explanation": explanation_elapsed
                    },
                    prediction_results=results
                )

                st.session_state["research_output_dir"] = str(
                    research_output_dir
                )

                st.session_state["research_summary"] = research_summary

            except Exception as research_error:
                st.session_state["research_save_error"] = str(
                    research_error
                )

        st.success(
            "Video prediction and explanation processing completed."
        )


# ============================================================
# DISPLAY PREDICTION RESULTS
# ============================================================

if "vsci_results" in st.session_state:

    results = st.session_state["vsci_results"]

    st.divider()

    st.header("4. Video prediction results")

    st.caption(
        f"Analysed video: "
        f"{st.session_state['vsci_filename']}"
    )

    # ========================================================
    # FINAL CAMERA PREDICTIONS
    # ========================================================

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Majority-vote camera",
            results["majority_camera"],
            results["majority_percentage"]
        )

    with col2:

        st.metric(
            "Average-softmax camera",
            results["average_camera"],
            results["average_percentage"]
        )

    st.caption(
        "Majority percentage is the percentage of sampled frames "
        "voting for a camera. Average-softmax is the mean model "
        "score across sampled frames. These are not verified "
        "real-world accuracy measurements."
    )

    # ========================================================
    # FRAME AGREEMENT
    # ========================================================

    st.divider()

    st.subheader("5. Frame agreement")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Frames analysed",
        len(results["frames"])
    )

    col2.metric(
        "Agreeing frames",
        results["agreeing"]
    )

    col3.metric(
        "Disagreeing frames",
        results["disagreeing"]
    )

    st.metric(
        "Frame agreement percentage",
        results["agreement"]
    )

    # ========================================================
    # TOP THREE RESULTS
    # ========================================================

    st.divider()

    st.subheader("6. Top camera predictions")

    col1, col2 = st.columns(2)

    with col1:

        st.write("Majority-vote top 3")

        if results["majority_top3"]:

            st.dataframe(
                results["majority_top3"],
                width="stretch",
                hide_index=True
            )

        else:

            st.write(
                "No majority results available."
            )

    with col2:

        st.write("Average-softmax top 3")

        if results["softmax_top3"]:

            st.dataframe(
                results["softmax_top3"],
                width="stretch",
                hide_index=True
            )

        else:

            st.write(
                "No softmax results available."
            )

    # ========================================================
    # FRAME-LEVEL PREDICTIONS
    # ========================================================

    st.divider()

    st.subheader("7. Frame-by-frame predictions")

    if results["frames"]:

        st.dataframe(
            results["frames"],
            width="stretch",
            hide_index=True
        )

        csv_buffer = io.StringIO()

        writer = csv.DictWriter(
            csv_buffer,
            fieldnames=results["frames"][0].keys()
        )

        writer.writeheader()

        writer.writerows(
            results["frames"]
        )

        st.download_button(
            "⬇️ Download frame predictions CSV",
            data=csv_buffer.getvalue(),
            file_name="vsci_frame_predictions.csv",
            mime="text/csv"
        )

    else:

        st.warning(
            "No frame-level predictions could be displayed."
        )

    # ========================================================
    # EXPLANATION RESULTS
    # ========================================================

    st.divider()

    st.header("8. Visual Explanation Results")

    explanation_results = (
        st.session_state.get(
            "explanation_results",
            []
        )
    )

    mode_used = (
        st.session_state.get(
            "explanation_mode_used",
            "fast"
        )
    )

    st.write(
        f"Explanation method: **"
        f"{'Grad-CAM' if mode_used == 'fast' else 'SHAP + Faithfulness'}**"
    )

    st.write(
        f"Successfully explained representative frames: "
        f"**{len(explanation_results)}**"
    )

    timing_col1, timing_col2, timing_col3 = st.columns(3)
    timing_col1.metric(
        "Prediction time",
        f"{st.session_state.get('prediction_elapsed', 0.0):.2f} sec"
    )
    timing_col2.metric(
        "Frame selection time",
        f"{st.session_state.get('selection_elapsed', 0.0):.2f} sec"
    )
    timing_col3.metric(
        "Explanation time",
        f"{st.session_state.get('explanation_elapsed', 0.0):.2f} sec"
    )

    st.caption(
        "Prediction time covers predict_my_video.py. Frame selection time "
        "includes loading the checkpoint and scoring candidate frames. "
        "Explanation time covers the Grad-CAM or SHAP explanation subprocesses."
    )

    # ========================================================
    # RESEARCH METRICS AND PERMANENT OUTPUTS
    # ========================================================

    research_summary = st.session_state.get("research_summary")

    if research_summary:
        st.divider()
        st.subheader("Research evaluation metrics")

        metric_a, metric_b = st.columns(2)

        stability = research_summary.get(
            "mean_temporal_stability"
        )
        agreement = research_summary.get(
            "selected_frame_prediction_agreement"
        )

        metric_a.metric(
            "Mean temporal stability",
            f"{stability * 100:.2f}%"
            if stability is not None else "N/A"
        )

        metric_b.metric(
            "Selected-frame prediction agreement",
            f"{agreement * 100:.2f}%"
            if agreement is not None else "N/A"
        )

        consistency = research_summary.get(
            "explanation_consistency"
        )

        if consistency:
            similarity = consistency.get(
                "pairwise_cosine_similarity_mean"
            )

            st.metric(
                "SHAP explanation consistency",
                f"{similarity:.4f}"
                if similarity is not None else "N/A"
            )

            st.caption(
                "Cosine similarity between normalized SHAP importance "
                "maps. This measures map similarity, not forensic reliability."
            )

        output_directory = st.session_state.get(
            "research_output_dir"
        )

        if output_directory:
            st.success(
                f"Research files permanently saved in: {output_directory}"
            )

        if consistency and output_directory:
            aggregate_file = (
                Path(output_directory) / "aggregate_shap_heatmap.png"
            )

            if aggregate_file.exists():
                st.image(
                    str(aggregate_file),
                    caption="Aggregated SHAP importance across representative frames",
                    width="stretch"
                )

        st.download_button(
            "Download research summary JSON",
            data=json.dumps(research_summary, indent=4),
            file_name="vsci_research_summary.json",
            mime="application/json"
        )

    if st.session_state.get("research_save_error"):
        st.warning(
            "Research output saving encountered an error: "
            + st.session_state["research_save_error"]
        )

    if explanation_results:

        for item in explanation_results:

            st.divider()

            st.subheader(
                f"Representative frame {item['position']}"
            )

            st.caption(
                f"Video frame {item['frame_number']} "
                f"of {item['total_frames']}"
            )

            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Selected camera", item["camera"])
            metric2.metric(
                "Prediction confidence",
                f"{item['confidence'] * 100:.2f}%"
            )
            metric3.metric(
                "Temporal agreement",
                f"{item['stability'] * 100:.2f}%"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    item["frame_image"],
                    caption="Original representative frame",
                    width="stretch"
                )

            with col2:

                st.image(
                    item["explanation_image"],
                    caption=(
                        "Grad-CAM explanation"
                        if mode_used == "fast"
                        else "SHAP explanation"
                    ),
                    width="stretch"
                )

            st.write(
                f"Predicted camera for this frame: "
                f"**{item['prediction']}**"
            )

            if mode_used == "detailed":

                report = item["faithfulness"]

                if report:

                    display_faithfulness(report, item["position"])

                else:

                    st.warning(
                        "Faithfulness report is not available "
                        "for this representative frame."
                    )

    if st.session_state.get("explanation_error"):

        st.warning(
            st.session_state["explanation_error"]
        )

    if not explanation_results:

        st.info(
            "No explanation images are available. "
            "Check the explanation error above."
        )

else:

    st.info(
        "Upload a video and click Analyse Video to begin."
    )


# ============================================================
# RESEARCH EVALUATION DASHBOARD
# ============================================================

# RESEARCH EVALUATION DASHBOARD

st.divider()
st.header("9. Research Evaluation Dashboard")

benchmark_file = (
    PROJECT_DIR / "results" / "research_benchmarks.csv"
)

research_runs_dir = (
    PROJECT_DIR / "results" / "research_runs"
)

if benchmark_file.exists():

    with open(
        benchmark_file,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:
        benchmark_rows = list(csv.DictReader(file))

    if benchmark_rows:

        # Convert recorded numeric values.
        numeric_fields = [
            "representative_frames",
            "prediction_seconds",
            "selection_seconds",
            "explanation_seconds",
            "measured_stage_total_seconds",
            "mean_selected_frame_confidence",
            "mean_temporal_stability",
            "selected_frame_prediction_agreement"
        ]

        for row in benchmark_rows:
            for field in numeric_fields:
                try:
                    row[field] = float(row[field])
                except (ValueError, TypeError):
                    row[field] = None

        st.subheader("Experiment overview")

        fast_runs = [
            row for row in benchmark_rows
            if row["mode"] == "fast"
        ]

        detailed_runs = [
            row for row in benchmark_rows
            if row["mode"] == "detailed"
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total experiments",
            len(benchmark_rows)
        )

        col2.metric(
            "Grad-CAM experiments",
            len(fast_runs)
        )

        col3.metric(
            "SHAP experiments",
            len(detailed_runs)
        )

        st.subheader("Recorded experiment results")

        display_fields = [
            "video",
            "mode",
            "representative_frames",
            "prediction_seconds",
            "selection_seconds",
            "explanation_seconds",
            "measured_stage_total_seconds",
            "majority_camera"
        ]

        st.dataframe(
            [
                {field: row.get(field) for field in display_fields}
                for row in benchmark_rows
            ],
            width="stretch",
            hide_index=True
        )

        st.subheader("Explanation runtime comparison")

        import matplotlib.pyplot as plt

        labels = [
            f"{row['video']} ({row['mode']})"
            for row in benchmark_rows
        ]

        explanation_times = [
            row["explanation_seconds"] or 0
            for row in benchmark_rows
        ]

        fig, ax = plt.subplots(figsize=(11, 5))

        ax.bar(labels, explanation_times)
        ax.set_ylabel("Explanation time (seconds)")
        ax.set_xlabel("Video and explanation method")
        ax.set_title("Grad-CAM versus SHAP runtime by experiment")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "These are measured runs, not necessarily repeated trials. "
            "Compare Grad-CAM and SHAP on the same video for a paired "
            "comparison. Results from different videos should not be "
            "treated as controlled comparisons."
        )

        st.subheader("Processing time breakdown")

        stage_labels = [
            f"{row['video']} ({row['mode']})"
            for row in benchmark_rows
        ]

        fig, ax = plt.subplots(figsize=(11, 5))

        prediction_times = [
            row["prediction_seconds"] or 0
            for row in benchmark_rows
        ]

        selection_times = [
            row["selection_seconds"] or 0
            for row in benchmark_rows
        ]

        explanation_times = [
            row["explanation_seconds"] or 0
            for row in benchmark_rows
        ]

        positions = list(range(len(benchmark_rows)))

        ax.bar(positions, prediction_times, label="Prediction")
        ax.bar(
            positions,
            selection_times,
            bottom=prediction_times,
            label="Frame selection"
        )

        bottoms = [
            prediction_times[i] + selection_times[i]
            for i in positions
        ]

        ax.bar(
            positions,
            explanation_times,
            bottom=bottoms,
            label="Explanation"
        )

        ax.set_xticks(positions)
        ax.set_xticklabels(stage_labels, rotation=25, ha="right")
        ax.set_ylabel("Time (seconds)")
        ax.set_title("Processing time breakdown")
        ax.legend()
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Download research benchmark data")

        st.download_button(
            "Download all benchmark records (CSV)",
            data=benchmark_file.read_bytes(),
            file_name="vsci_research_benchmarks.csv",
            mime="text/csv",
            key="dashboard_benchmark_download"
        )

    else:
        st.info("No benchmark experiments have been recorded yet.")

else:
    st.info(
        "Benchmark file not found. Run a video experiment first."
    )


# ============================================================
# SAVED SHAP EXPLANATION RESULTS
# ============================================================

st.subheader("Saved SHAP explanation results")

if research_runs_dir.exists():

    detailed_runs = sorted(
        [
            folder for folder in research_runs_dir.iterdir()
            if folder.is_dir() and folder.name.endswith("_detailed")
        ],
        key=lambda folder: folder.name,
        reverse=True
    )

    if detailed_runs:

        for run_dir in detailed_runs:

            summary_file = run_dir / "research_summary.json"
            heatmap_file = run_dir / "aggregate_shap_heatmap.png"

            with st.expander(
                f"SHAP experiment: {run_dir.name}"
            ):

                if summary_file.exists():

                    with open(
                        summary_file,
                        "r",
                        encoding="utf-8"
                    ) as file:
                        saved_summary = json.load(file)

                    consistency = saved_summary.get(
                        "explanation_consistency"
                    )

                    if consistency:
                        similarity = consistency.get(
                            "pairwise_cosine_similarity_mean"
                        )

                        st.metric(
                            "SHAP explanation consistency",
                            f"{similarity:.4f}"
                            if similarity is not None else "N/A"
                        )

                    st.write(
                        "Video:",
                        saved_summary.get("video", "Unknown")
                    )

                    st.write(
                        "Explanation mode:",
                        saved_summary.get("mode", "detailed")
                    )

                    st.download_button(
                        "Download this SHAP research summary",
                        data=json.dumps(
                            saved_summary,
                            indent=4
                        ),
                        file_name=f"{run_dir.name}_summary.json",
                        mime="application/json",
                        key=f"summary_{run_dir.name}"
                    )

                if heatmap_file.exists():

                    st.image(
                        str(heatmap_file),
                        caption="Aggregated SHAP importance map",
                        width="stretch"
                    )

                else:
                    st.info(
                        "No aggregate SHAP heatmap was saved for this run."
                    )

    else:
        st.info(
            "No detailed SHAP experiments have been saved yet."
        )

else:
    st.info("Research runs directory does not exist yet.")

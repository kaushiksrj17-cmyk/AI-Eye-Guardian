from streamlit_autorefresh import st_autorefresh
import streamlit as st
import cv2
import mediapipe as mp
import time
import pandas as pd

st.set_page_config(page_title="AI Eye Guardian", layout="centered")

st.title("👁️ AI Eye Guardian Dashboard")

run = st.checkbox("Start Camera")

# AUTO REFRESH (IMPORTANT)
st_autorefresh(interval=200, key="refresh")

FRAME_WINDOW = st.image([])

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

LEFT_EYE = [33, 160, 158, 133, 153, 144]

# ---------------- SESSION STATE ----------------
if "blink_count" not in st.session_state:
    st.session_state.blink_count = 0
    st.session_state.start_time = time.time()
    st.session_state.blink_data = []
    st.session_state.time_data = []

# ---------------- FUNCTIONS ----------------
def calculate_blink(landmarks, eye_indices):
    eye = [landmarks[i] for i in eye_indices]
    vertical1 = abs(eye[1].y - eye[5].y)
    vertical2 = abs(eye[2].y - eye[4].y)
    horizontal = abs(eye[0].x - eye[3].x)
    return (vertical1 + vertical2) / (2.0 * horizontal)

def calculate_distance(landmarks):
    left = landmarks[33]
    right = landmarks[263]
    width = abs(left.x - right.x)
    return 1 / width if width != 0 else 0

# ---------------- CAMERA ----------------
if run:
    cap = cv2.VideoCapture(0)

    ret, frame = cap.read()

    if not ret:
        st.error("Camera not working")
    else:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        if result.multi_face_landmarks:
            for face_landmarks in result.multi_face_landmarks:

                blink_ratio = calculate_blink(face_landmarks.landmark, LEFT_EYE)

                if blink_ratio < 0.25:
                    st.session_state.blink_count += 1

                elapsed = time.time() - st.session_state.start_time
                blink_rate = (st.session_state.blink_count / elapsed) * 60

                score = min(100, int(blink_rate * 5))
                distance = calculate_distance(face_landmarks.landmark)

                # Save data
                st.session_state.blink_data.append(blink_rate)
                st.session_state.time_data.append(elapsed)

                # DISPLAY METRICS
                col1, col2 = st.columns(2)

                col1.metric("Blink Rate", f"{int(blink_rate)} / min")
                col2.metric("Eye Health Score", score)

                if distance > 4:
                    st.error("⚠️ TOO CLOSE TO SCREEN!")
                else:
                    st.success("✅ Safe Distance")

                if blink_rate < 10:
                    st.warning("⚠️ HIGH EYE STRAIN - TAKE A BREAK!")

        FRAME_WINDOW.image(frame, channels="BGR")

    cap.release()

# ---------------- GRAPH ----------------
if st.session_state.time_data:
    st.subheader("📊 Eye Activity Graph")

    df = pd.DataFrame({
        "Time": st.session_state.time_data,
        "Blink Rate": st.session_state.blink_data
    })

    st.line_chart(df.set_index("Time"))
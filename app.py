"""TrapCount: đếm số lần ghi nhận Chim / Khỉ / Chồn theo camera.

    streamlit run app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import count as C

WEIGHTS = C.ROOT / "models" / "final.pt"
LABELS = {"chim": "Chim", "khi": "Khỉ", "chon": "Chồn"}

st.set_page_config(page_title="TrapCount", layout="wide")
st.title("TrapCount · đếm động vật từ ảnh camera bẫy")
st.caption("Một lần ghi nhận = một sequence; cùng camera, cùng nhóm cách nhau dưới 30 phút được gộp làm một. "
           "RAI = số lần ghi nhận / 100 ngày camera hoạt động.")

with st.sidebar:
    st.header("Dữ liệu")
    source = st.radio("Nguồn ảnh", ["Tập dữ liệu (data/manifest.csv)", "Thư mục ảnh mới"])
    if source.startswith("Tập"):
        split = st.selectbox("Split", ["test", "val"])
    else:
        folder = st.text_input("Đường dẫn thư mục (mỗi thư mục con là một camera)")
    st.header("Bộ phát hiện")
    options = (["Model (models/final.pt)"] if WEIGHTS.exists() else []) + ["Nhãn thật (chưa có model)"]
    detector = st.radio("Dùng", options,
                        help="Khi chưa có model, app đếm bằng nhãn thật để kiểm tra luật đếm và giao diện.")
    use_model = detector.startswith("Model")
    conf = st.slider("Ngưỡng conf", 0.05, 0.9, C.read_conf(), 0.05, disabled=not use_model,
                     help="Mặc định đọc từ models/conf.txt (đã chọn trên val).")
    run = st.button("Đếm", type="primary")


@st.cache_data(show_spinner="Đang chạy model…")
def predict(paths_key, _records):  # _ : streamlit không băm danh sách bản ghi
    return C.yolo_detections(_records, WEIGHTS)


if run:
    if source.startswith("Tập"):
        records, spans = C.records_from_manifest(split), C.camera_spans()
    else:
        if not folder or not Path(folder).is_dir():
            st.error("Thư mục không tồn tại.")
            st.stop()
        records, spans = C.fill_sequences(C.records_from_folder(folder)), None
    if not records:
        st.warning("Không tìm thấy ảnh.")
        st.stop()

    if use_model:
        dets, missing = predict(tuple(str(r["path"]) for r in records), records)
        if missing:
            st.warning(f"{missing} ảnh chưa tải về nên bị bỏ qua. Chạy `python src/download_data.py --splits {split if source.startswith('Tập') else 'test'}`.")
            records = [r for r in records if Path(r["path"]).exists()]
        threshold = conf
    else:
        if not source.startswith("Tập"):
            st.error("Ảnh mới không có nhãn thật: cần models/final.pt.")
            st.stop()
        dets, threshold = C.gt_detections(), 1.0

    events = C.count_events(records, dets, threshold)
    summary = C.summarize(records, events, spans)
    df = pd.DataFrame(summary)

    cols = st.columns(4)
    cols[0].metric("Camera", len(df))
    for i, (k, v) in enumerate(LABELS.items(), 1):
        cols[i].metric(f"Lần ghi nhận · {v}", int(df[f"{k}_lan"].sum()))

    st.subheader("Gợi ý")
    tips = C.suggestions(summary, events)
    for t in tips or ["Không có gợi ý."]:
        st.write("• " + t)

    left, right = st.columns(2)
    with left:
        st.subheader("Camera có RAI cao nhất")
        rai = df.set_index("camera")[[f"{k}_rai" for k in LABELS]].rename(columns=lambda c: LABELS[c[:-4]])
        st.bar_chart(rai.loc[rai.sum(axis=1).sort_values(ascending=False).index[:15]])
    with right:
        st.subheader("Giờ hoạt động (số lần ghi nhận theo giờ)")
        hours = pd.DataFrame(0, index=range(24), columns=list(LABELS.values()))
        for e in events:
            hours.loc[e["start"].hour, LABELS[C.CLASSES[e["cls"]]]] += 1
        st.bar_chart(hours)

    st.subheader("Bảng đếm theo camera")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Tải CSV", df.to_csv(index=False).encode("utf-8-sig"), "trapcount.csv", "text/csv")

    with st.expander("Danh sách lần ghi nhận"):
        st.dataframe(pd.DataFrame([{**e, "nhom": LABELS[C.CLASSES[e["cls"]]]} for e in events]).drop(columns="cls"),
                     use_container_width=True, hide_index=True)
else:
    st.info("Chọn nguồn ảnh ở thanh bên rồi bấm **Đếm**.")

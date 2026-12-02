"""TrapCount: đếm số lần ghi nhận Chim / Khỉ / Chồn theo camera, bản đồ mô phỏng và nhật ký ghi nhận.

    streamlit run app.py
"""
import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import count as C

WEIGHTS = C.ROOT / "models" / "final.pt"
LABELS = {"chim": "Chim", "khi": "Khỉ", "chon": "Chồn"}
STATUS_LABELS = {"cho_xac_nhan": "Chờ xác nhận", "tu_dong": "Tự động", "da_xac_nhan": "Đã xác nhận", "sai": "Sai"}

st.set_page_config(page_title="TrapCount", layout="wide")
st.title("TrapCount · đếm động vật từ ảnh camera bẫy")
st.caption("Các lần ghi nhận cùng camera và cùng nhóm cách nhau dưới 30 phút được gộp làm một. "
           "RAI là số lần ghi nhận trên 100 ngày camera hoạt động.")

with st.sidebar:
    st.header("Dữ liệu")
    source = st.radio("Nguồn ảnh", ["Tập dữ liệu (data/manifest.csv)", "Thư mục ảnh mới"])
    from_manifest = source.startswith("Tập")
    if from_manifest:
        split = st.selectbox("Split", ["test", "val"])
    else:
        folder = st.text_input("Đường dẫn thư mục (mỗi thư mục con là một camera)")
    st.header("Bộ phát hiện")
    options = (["Model (models/final.pt)"] if WEIGHTS.exists() else []) + ["Nhãn thật (kiểm tra luật đếm)"]
    detector = st.radio("Dùng", options,
                        help="Khi chưa có model, app đếm bằng nhãn thật để kiểm tra luật đếm và giao diện.")
    use_model = detector.startswith("Model")
    conf = st.slider("Ngưỡng conf", 0.05, 0.9, C.read_conf(), 0.05, disabled=not use_model,
                     help="Mặc định đọc từ models/conf.txt (đã chọn trên val).")
    run = st.button("Đếm", type="primary")


@st.cache_data(show_spinner="Đang chạy model…")
def predict(files_key, weights_key, _records):
    return C.yolo_detections(_records, WEIGHTS)


if run:
    st.session_state.pop("result", None)
    if from_manifest:
        records, spans = C.records_from_manifest(split), C.camera_spans()
    else:
        if not folder or not Path(folder).is_dir():
            st.error("Thư mục không tồn tại.")
            st.stop()
        records, spans = C.fill_sequences(C.records_from_folder(folder)), None
    if not records:
        st.warning("Không tìm thấy ảnh.")
        st.stop()

    total = len(records)
    if use_model:
        records = [r for r in records if r["path"].is_file()]
        if not records:
            st.warning(f"Chưa có ảnh để chạy model. Tải ảnh bằng `python src/download_data.py --splits {split}`."
                       if from_manifest else "Không tìm thấy ảnh trong thư mục.")
            st.stop()
        files_key = tuple((r["image_id"], C.file_stamp(r["path"])) for r in records)
        dets, _ = predict(files_key, C.file_stamp(WEIGHTS), records)
        threshold, band = conf, C.REVIEW_BAND
    else:
        if not from_manifest:
            st.error("Ảnh mới không có nhãn thật: cần models/final.pt.")
            st.stop()
        dets, threshold, band = C.gt_detections(), 1.0, 0.0

    events = C.count_events(records, dets, threshold)
    # nhật ký riêng cho nhãn thật, để không lẫn với kết quả của model
    log_path = C.ROOT / "data" / ("sightings.csv" if use_model else "sightings_gt.csv")
    new_ids = C.update_sightings(log_path, C.sighting_rows(events, threshold, band))
    st.session_state.result = {
        "events": events, "summary": C.summarize(records, events, spans), "log_path": log_path,
        "new_ids": new_ids, "cameras": sorted({r["camera"] for r in records}),
        "input": split if from_manifest else folder,
        "processed": len(records), "total": total,
        "method": f"model · conf {threshold:g}" if use_model else "nhãn thật",
        "split": split if from_manifest else None,
    }

res = st.session_state.get("result")
if not res:
    st.info("Chọn nguồn ảnh ở thanh bên rồi bấm **Đếm**.")
    st.stop()

events, summary, df = res["events"], res["summary"], pd.DataFrame(res["summary"])
st.caption(f"Lượt đếm · {res['input']} · {res['method']} · {res['processed']}/{res['total']} ảnh.")
if res["processed"] < res["total"]:
    hint = f" Tải thêm bằng `python src/download_data.py --splits {res['split']}`." if res["split"] else ""
    st.warning(f"Bảng đếm chỉ gồm các ảnh có trên máy.{hint}")

tab_count, tab_map, tab_log = st.tabs(["Đếm", "Bản đồ (mô phỏng)", "Nhật ký ghi nhận"])

# ---------- tab đếm ----------
with tab_count:
    cols = st.columns(4)
    cols[0].metric("Camera", len(df))
    for i, (k, v) in enumerate(LABELS.items(), 1):
        cols[i].metric(f"Lần ghi nhận · {v}", int(df[f"{k}_lan"].sum()))

    st.subheader("Gợi ý")
    for t in C.suggestions(summary, events) or ["Không có gợi ý."]:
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
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Tải CSV", df.to_csv(index=False).encode("utf-8-sig"), "trapcount.csv", "text/csv")

# ---------- nhật ký (dùng chung cho bản đồ) ----------
log = pd.DataFrame(C.read_sightings(res["log_path"]), columns=C.SIGHTING_FIELDS)
if not log.empty:
    log["lat"], log["lon"] = log["lat"].astype(float), log["lon"].astype(float)
    log["so_con_toi_thieu"] = log["so_con_toi_thieu"].astype(int)
    log["bat_dau_dt"] = pd.to_datetime(log["bat_dau"])
    log["moi"] = log["id"].isin(res["new_ids"])

# ---------- tab bản đồ ----------
with tab_map:
    st.warning("**Vị trí minh họa, không phải vị trí thật của camera.** SWG không công bố tọa độ để bảo vệ loài "
               "bị đe dọa; mỗi camera được gán một điểm giả cố định theo mã camera.")
    if log.empty:
        st.info("Nhật ký chưa có lần ghi nhận nào.")
    else:
        c1, c2, c3 = st.columns([2, 4, 2])
        groups = c1.multiselect("Nhóm", list(LABELS), default=list(LABELS), format_func=LABELS.get)
        lo, hi = log["bat_dau_dt"].min().date(), log["bat_dau_dt"].max().date()
        when = c2.slider("Khoảng thời gian", lo, hi, (lo, hi), format="YYYY-MM-DD") if lo < hi else (lo, hi)
        hide_wrong = c3.checkbox("Ẩn lần đã đánh dấu Sai", value=True)

        view = log[log["nhom"].isin(groups) & log["bat_dau_dt"].dt.date.between(*when)]
        if hide_wrong:
            view = view[view["trang_thai"] != "sai"]

        cams = pd.DataFrame({"camera": res["cameras"]})
        cams[["lat", "lon"]] = cams["camera"].apply(lambda c: pd.Series(C.fake_coords(c)))
        agg = (view.groupby("camera")
               .agg(lan=("id", "size"), max_con=("so_con_toi_thieu", "max"), gan_nhat=("bat_dau", "max"),
                    cho=("trang_thai", lambda s: int((s == "cho_xac_nhan").sum())), moi=("moi", "any"))
               .reset_index())
        cams = cams.merge(agg, on="camera", how="left").fillna({"lan": 0, "max_con": 0, "gan_nhat": "—", "cho": 0, "moi": False})
        cams["radius"] = 1500 + 1200 * cams["lan"].clip(upper=30) ** 0.5
        cams["ping_r"] = cams["radius"] * 1.8
        cams["mau"] = cams.apply(lambda r: [230, 120, 0, 200] if r["cho"] else [30, 150, 80, 200], axis=1)

        layers = [
            pdk.Layer("ScatterplotLayer", cams[cams["lan"] == 0], get_position=["lon", "lat"], get_radius=1200,
                      stroked=True, filled=False, get_line_color=[120, 120, 120], line_width_min_pixels=1,
                      radius_min_pixels=3, pickable=True),
            pdk.Layer("ScatterplotLayer", cams[cams["lan"] > 0], get_position=["lon", "lat"], get_radius="radius",
                      get_fill_color="mau", radius_min_pixels=4, pickable=True),
            # "ping": camera có lần ghi nhận mới trong lượt đếm vừa chạy
            pdk.Layer("ScatterplotLayer", cams[cams["moi"]], get_position=["lon", "lat"], get_radius="ping_r",
                      stroked=True, filled=False, get_line_color=[220, 30, 30], line_width_min_pixels=3,
                      radius_min_pixels=8),
        ]
        st.pydeck_chart(pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(latitude=17.0, longitude=106.5, zoom=6.3),
            tooltip={"text": "{camera}\n{lan} lần ghi nhận · tối đa {max_con} con\nGần nhất: {gan_nhat}\nChờ xác nhận: {cho}"},
        ))
        st.caption(f"⚪ camera chưa ghi nhận · 🟢 có ghi nhận · 🟠 có lần chờ xác nhận · 🔴 vòng đỏ = ghi nhận mới "
                   f"trong lượt đếm này ({int(view['moi'].sum())} lần). Kích thước điểm theo số lần ghi nhận.")

# ---------- tab nhật ký ----------
with tab_log:
    st.caption(f"File: `{res['log_path'].relative_to(C.ROOT)}` · tích lũy qua các lượt đếm, chạy lại không tạo dòng trùng. "
               "Đây là nhật ký **lần ghi nhận**, không phải từng cá thể.")
    if log.empty:
        st.info("Nhật ký trống.")
    else:
        f1, f2 = st.columns(2)
        g = f1.multiselect("Nhóm ", list(LABELS), default=list(LABELS), format_func=LABELS.get)
        stt = f2.multiselect("Trạng thái", C.STATUSES, default=C.STATUSES, format_func=STATUS_LABELS.get)
        shown = log[log["nhom"].isin(g) & log["trang_thai"].isin(stt)].sort_values("bat_dau", ascending=False)
        cols = ["id", "nhom", "camera", "bat_dau", "so_con_toi_thieu", "conf_max", "trang_thai", "dot", "moi"]
        edited = st.data_editor(
            shown[cols], hide_index=True, width="stretch", key="log_editor",
            disabled=[c for c in cols if c != "trang_thai"],
            column_config={"trang_thai": st.column_config.SelectboxColumn("trang_thai", options=C.STATUSES, required=True),
                           "moi": st.column_config.CheckboxColumn("mới")},
        )
        saved_status = shown.set_index("id")["trang_thai"]
        changes = {r["id"]: r["trang_thai"] for _, r in edited.iterrows()
                   if r["trang_thai"] != saved_status.at[r["id"]]}
        b1, b2 = st.columns([1, 4])
        if b1.button(f"Lưu trạng thái ({len(changes)})", disabled=not changes):
            C.set_statuses(res["log_path"], changes)
            st.success(f"Đã lưu {len(changes)} thay đổi.")
            st.rerun()
        b2.download_button("Tải nhật ký CSV", log[C.SIGHTING_FIELDS].to_csv(index=False).encode("utf-8-sig"),
                           "sightings.csv", "text/csv")

        st.subheader("Xem ảnh để xác nhận")
        pick = st.selectbox("Lần ghi nhận", shown["id"].tolist())
        if pick:
            paths = [str(C.ROOT / p) for p in log.set_index("id").at[pick, "anh"].split(";") if p and (C.ROOT / p).exists()]
            if paths:
                st.image(paths[:6], width=320, caption=[Path(p).name for p in paths[:6]])
            else:
                st.info("Ảnh của lần ghi nhận này chưa tải về máy.")

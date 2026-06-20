import base64
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.agent_report import generate_agent_report
from src.detector import FishDetector
from src.enhance import calculate_image_quality, enhance_image


OUTPUT_UPLOAD_DIR = Path("output") / "uploaded"
OUTPUT_DETECTED_DIR = Path("output") / "detected"


st.set_page_config(
    page_title="水下鱼类目标检测系统",
    page_icon=":fish:",
    layout="wide",
)


@st.cache_resource
def load_detector():
    return FishDetector("weights/best.pt")


@st.cache_data
def image_data_uri(path):
    image_path = Path(path)
    if not image_path.exists():
        return ""

    suffix = image_path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:image/{mime};base64,{encoded}"


@st.cache_data(show_spinner=False)
def remote_image_bytes(url, referer):
    request = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0 Safari/537.36"
            ),
            "Referer": referer or "https://baike.baidu.com/",
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
        },
    )

    try:
        with urlopen(request, timeout=8) as response:
            content_type = response.headers.get("Content-Type", "")
            data = response.read()
    except (HTTPError, URLError, TimeoutError, OSError):
        return None

    if not data or not content_type.lower().startswith("image/"):
        return None
    return data


@st.cache_data
def find_category_example_images(class_items):
    examples = {}
    pending = {int(class_id): name for class_id, name in class_items}

    for split in ("valid", "test", "train"):
        label_dir = Path("dataset") / split / "labels"
        image_dir = Path("dataset") / split / "images"
        if not label_dir.exists() or not image_dir.exists():
            continue

        for label_path in sorted(label_dir.glob("*.txt")):
            if not pending:
                return examples

            try:
                lines = label_path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                lines = label_path.read_text(errors="ignore").splitlines()

            class_ids = set()
            for line in lines:
                parts = line.strip().split()
                if parts and parts[0].isdigit():
                    class_ids.add(int(parts[0]))

            matched = [class_id for class_id in pending if class_id in class_ids]
            if not matched:
                continue

            image_path = None
            for suffix in (".png", ".jpg", ".jpeg"):
                candidate = image_dir / f"{label_path.stem}{suffix}"
                if candidate.exists():
                    image_path = candidate
                    break

            if image_path is None:
                continue

            image_uri = image_data_uri(str(image_path))
            for class_id in matched:
                examples[pending[class_id]] = image_uri
                pending.pop(class_id, None)

    return examples


def pil_to_bgr(pil_image):
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_detection_outputs(uploaded_file, result_image):
    OUTPUT_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DETECTED_DIR.mkdir(parents=True, exist_ok=True)

    source_name = Path(uploaded_file.name)
    safe_stem = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in source_name.stem).strip("_")
    if not safe_stem:
        safe_stem = "underwater_image"

    suffix = source_name.suffix.lower() if source_name.suffix.lower() in {".jpg", ".jpeg", ".png"} else ".png"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    uploaded_path = OUTPUT_UPLOAD_DIR / f"{timestamp}_{safe_stem}{suffix}"
    detected_path = OUTPUT_DETECTED_DIR / f"{timestamp}_{safe_stem}_detected.png"

    uploaded_path.write_bytes(uploaded_file.getvalue())
    cv2.imwrite(str(detected_path), result_image)
    return uploaded_path, detected_path


FISH_CATEGORY_CN = {
    "Acanthuridae (Surgeonfishes)": "刺尾鱼科",
    "Balistidae (Triggerfishes)": "鳞鲀科",
    "Carangidae (Jacks)": "鲹科",
    "Ephippidae (Spadefishes)": "白鲳科",
    "Labridae (Wrasse)": "隆头鱼科",
    "Lutjanidae (Snappers)": "笛鲷科",
    "Pomacanthidae (Angelfishes)": "盖刺鱼科",
    "Pomacentridae (Damselfishes)": "雀鲷科",
    "Scaridae (Parrotfishes)": "鹦嘴鱼科",
    "Scombridae (Tunas)": "鲭科",
    "Serranidae (Groupers)": "鮨科",
    "Shark (Selachimorpha)": "鲨鱼",
    "Zanclidae (Moorish Idol)": "镰鱼科",
}


FISH_CATEGORY_DETAILS = {
    "Acanthuridae (Surgeonfishes)": {
        "cn": "刺尾鱼科",
        "intro": "刺尾鱼科隶属鲈形目，尾柄上有一个或数个锋利硬棘，体形多为卵圆形或长椭圆形且侧扁，常见于热带浅水珊瑚礁海域。",
        "image": "https://bkimg.cdn.bcebos.com/pic/4b90f603738da9774b9a26d0b051f8198718e390?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "图片来源：百度百科「刺尾鱼科」词条",
        "source": "https://baike.baidu.com/item/%E5%88%BA%E5%B0%BE%E9%B1%BC%E7%A7%91/5057677",
    },
    "Balistidae (Triggerfishes)": {
        "cn": "鳞鲀科",
        "intro": "鳞鲀科为鲀形目鱼类，体侧扁，表皮覆盖粗厚板状鳞片，第一背鳍硬棘与第二鳍棘形成类似“扳机”的防御结构。",
        "image": "https://bkimg.cdn.bcebos.com/pic/00e93901213fb80e7bec98b9af81382eb9389b503e06?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "图片来源：百度百科「鳞鲀科」词条",
        "source": "https://baike.baidu.com/item/%E9%B3%9E%E9%B2%80%E7%A7%91/5050715",
    },
    "Carangidae (Jacks)": {
        "cn": "鲹科",
        "intro": "鲹是鲹科鱼类的统称，多为暖水性海洋鱼类，体形侧扁、游速快，常在中上层水域集群洄游，分布于太平洋、印度洋和大西洋。",
        "image": "https://bkimg.cdn.bcebos.com/pic/dbb44aed2e738bd4c3ca1123aa8b87d6277ff93d?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "图片来源：百度百科「鲹」词条",
        "source": "https://baike.baidu.com/item/%E9%B2%B9/4842721",
    },
    "Ephippidae (Spadefishes)": {
        "cn": "白鲳科",
        "intro": "白鲳科广泛分布于热带和亚热带海域，包含白鲳属、燕鱼属等类群；代表种圆眼燕鱼体极侧扁，成鱼常具深色横带。",
        "image": "https://bkimg.cdn.bcebos.com/pic/b64543a98226cffc68d40030b9014a90f703eab2?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "代表图来源：百度百科「圆眼燕鱼」词条",
        "source": "https://baike.baidu.com/item/%E7%99%BD%E9%B2%B3%E7%A7%91/7643172",
    },
    "Labridae (Wrasse)": {
        "cn": "隆头鱼科",
        "intro": "隆头鱼科为鲈形目隆头鱼亚目鱼类，种类丰富，口部可前伸，常具犬齿状前颌齿，许多种类体色鲜艳并生活在珊瑚礁环境。",
        "image": "https://bkimg.cdn.bcebos.com/pic/b3fb43166d224f4a20a4d96088a087529822720e7b32?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "图片来源：百度百科「隆头鱼科」词条",
        "source": "https://baike.baidu.com/item/%E9%9A%86%E5%A4%B4%E9%B1%BC%E7%A7%91/2924676",
    },
    "Lutjanidae (Snappers)": {
        "cn": "笛鲷科",
        "intro": "笛鲷科属于鲈形目鲈亚目，全球种类较多，多为底栖、卵生和肉食性鱼类，是热带与亚热带海域常见类群。",
        "image": "https://bkimg.cdn.bcebos.com/pic/fc1f4134970a304ec27d5451dfc8a786c9175c3a?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "图片来源：百度百科「笛鲷科」词条",
        "source": "https://baike.baidu.com/item/%E7%AC%9B%E9%B2%B7%E7%A7%91/7624345",
    },
    "Pomacanthidae (Angelfishes)": {
        "cn": "盖刺鱼科",
        "intro": "盖刺鱼科通称盖刺鱼，常见于珊瑚礁环境，体色艳丽，幼鱼和成鱼体色常不同，前鳃盖骨角有一枚向后的强棘。",
        "image": "https://bkimg.cdn.bcebos.com/pic/3ac79f3df8dcd100288efcce728b4710b8122fca?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "图片来源：百度百科「盖刺鱼科」词条",
        "source": "https://baike.baidu.com/item/%E7%9B%96%E5%88%BA%E9%B1%BC%E7%A7%91/7492931",
    },
    "Pomacentridae (Damselfishes)": {
        "cn": "雀鲷科",
        "intro": "雀鲷科是热带珊瑚礁中种类和数量都很突出的鱼类，多为小型热带鱼，常在沿岸岩石和珊瑚礁之间活动。",
        "image": "https://bkimg.cdn.bcebos.com/pic/3790312e4553e9144fc22695?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "图片来源：百度百科「雀鲷科」词条",
        "source": "https://baike.baidu.com/item/%E9%9B%80%E9%B2%B7%E7%A7%91/5057755",
    },
    "Scaridae (Parrotfishes)": {
        "cn": "鹦嘴鱼科",
        "intro": "鹦嘴鱼科为海洋鱼类，上下颌齿常愈合成坚硬的鹦鹉喙状齿板，体色具有明显性别和成长阶段差异，多见于珊瑚礁。",
        "image": "https://bkimg.cdn.bcebos.com/pic/c8177f3e6709c93d96f4ee9b9c3df8dcd100545c?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "图片来源：百度百科「鹦嘴鱼科」词条",
        "source": "https://baike.baidu.com/item/%E9%B9%A6%E5%98%B4%E9%B1%BC%E7%A7%91/5057471",
    },
    "Scombridae (Tunas)": {
        "cn": "鲭科",
        "intro": "鲭科为快速游泳的中上层鱼类，广泛分布于热带、亚热带和温带海域，体形多呈梭形，尾鳍深叉。",
        "image": "https://bkimg.cdn.bcebos.com/pic/b8389b504fc2d562b606b4f7e51190ef76c66c99?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "图片来源：百度百科「鲭科」词条",
        "source": "https://baike.baidu.com/item/%E9%B2%AD%E7%A7%91/10991506",
    },
    "Serranidae (Groupers)": {
        "cn": "鮨科",
        "intro": "鮨科属于鲈形目鲈亚目，常见类群包括石斑鱼等，多为海水鱼类，广泛分布于热带至温带海域。",
        "image": "https://bkimg.cdn.bcebos.com/pic/728da9773912b31ba4c112b58d18367adbb4e1f9?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "图片来源：百度百科「鮨科」词条",
        "source": "https://baike.baidu.com/item/%E9%AE%A8%E7%A7%91/7584729",
    },
    "Shark (Selachimorpha)": {
        "cn": "鲨鱼",
        "intro": "鲨鱼是软骨鱼纲、鲨形总目动物的统称，体形通常呈纺锤形，肌肉发达，鳃裂侧位，不同类群体型差异很大。",
        "image": "https://bkimg.cdn.bcebos.com/pic/faf2b2119313b07eca800b2ed38d862397dda14426d8?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "图片来源：百度百科「鲨鱼」词条",
        "source": "https://baike.baidu.com/item/%E9%B2%A8%E9%B1%BC/40174",
    },
    "Zanclidae (Moorish Idol)": {
        "cn": "镰鱼科",
        "intro": "镰鱼为鲈形目镰鱼科镰鱼属鱼类，身体侧扁而高，吻尖且前突，体色以白黄与黑色宽横带为主要特征。",
        "image": "https://bkimg.cdn.bcebos.com/pic/c83d70cf3bc79f3dbe39aabcbaa1cd11738b2965?x-bce-process=image/resize,m_lfit,w_536,limit_1/quality,Q_70",
        "image_note": "代表图来源：百度百科「镰鱼」词条",
        "source": "https://baike.baidu.com/item/%E9%95%B0%E9%B1%BC/5858871",
    },
}


def render_category_intro(detector):
    if isinstance(detector.names, dict):
        class_items = tuple((int(class_id), name) for class_id, name in detector.names.items())
    else:
        class_items = tuple((index, name) for index, name in enumerate(detector.names))
    names = [name for _, name in class_items]

    if not names:
        return

    selected_name = st.session_state.get("selected_category_name")
    if selected_name not in names:
        selected_name = names[0]
        st.session_state.selected_category_name = selected_name

    st.markdown("### 当前模型可检测的鱼类类别")
    st.caption("点击类别查看百度百科来源的真实介绍与图片。")

    category_cols = st.columns(4)
    for index, name in enumerate(names):
        label = FISH_CATEGORY_CN.get(name, name)
        button_label = f"✓ {label}" if name == selected_name else label
        with category_cols[index % 4]:
            if st.button(button_label, key=f"category_button_{index}", use_container_width=True, help=name):
                st.session_state.selected_category_name = name
                selected_name = name

    details = FISH_CATEGORY_DETAILS.get(selected_name)
    if not details:
        return

    with st.container(border=True):
        image_col, text_col = st.columns([1, 1.45], vertical_alignment="center")
        with image_col:
            image_data = remote_image_bytes(details["image"], details["source"])
            if image_data:
                st.image(image_data, caption=details.get("image_note", "图片来源：百度百科"), use_container_width=True)
            else:
                st.warning("图片暂时无法加载，请点击右侧百度百科来源查看原图。")
        with text_col:
            st.subheader(details["cn"])
            st.caption(selected_name)
            st.write(details["intro"])
            st.link_button("打开百度百科来源", details["source"], use_container_width=True)


def mode_params(mode):
    if mode == "高召回鱼群":
        return {
            "iou": 0.75,
            "augment": True,
            "recall_boost": True,
            "secondary_conf": 0.03,
            "duplicate_iou": 0.65,
            "max_extra": 64,
            "min_area_ratio": 0.0001,
            "max_area_ratio": 0.50,
            "use_slicing": False,
        }

    if mode == "精准少误检":
        return {
            "iou": 0.45,
            "augment": False,
            "recall_boost": False,
            "secondary_conf": 0.05,
            "duplicate_iou": 0.35,
            "max_extra": 0,
            "min_area_ratio": 0.0001,
            "max_area_ratio": 0.35,
            "use_slicing": False,
        }

    return {
        "iou": 0.55,
        "augment": False,
        "recall_boost": True,
        "secondary_conf": 0.05,
        "duplicate_iou": 0.45,
        "max_extra": 8,
        "min_area_ratio": 0.0001,
        "max_area_ratio": 0.45,
        "use_slicing": False,
    }


def run_detection(
    detector,
    original_bgr,
    enhanced_bgr,
    detect_input,
    mode,
    conf,
    imgsz,
    selected_classes,
):
    params = mode_params(mode)
    common = {
        "conf": conf,
        "imgsz": imgsz,
        "iou": params["iou"],
        "augment": params["augment"],
        "classes": selected_classes,
        "min_area_ratio": params["min_area_ratio"],
        "max_area_ratio": params["max_area_ratio"],
    }

    if params["recall_boost"]:
        if detect_input == "原图":
            images = [original_bgr]
        elif detect_input == "增强图":
            images = [enhanced_bgr]
        else:
            images = [original_bgr, enhanced_bgr]

        return detector.detect_recall_boost(
            images,
            display_image=original_bgr,
            conf=conf,
            secondary_conf=params["secondary_conf"],
            imgsz=imgsz,
            iou=params["iou"],
            augment=params["augment"],
            classes=selected_classes,
            min_area_ratio=params["min_area_ratio"],
            max_area_ratio=params["max_area_ratio"],
            duplicate_iou=params["duplicate_iou"],
            max_extra=params["max_extra"],
        )

    if detect_input == "原图":
        return detector.detect(original_bgr, use_slicing=params["use_slicing"], **common)

    if detect_input == "增强图":
        return detector.detect(enhanced_bgr, use_slicing=params["use_slicing"], **common)

    return detector.detect_ensemble(
        [original_bgr, enhanced_bgr],
        display_image=original_bgr,
        **common,
    )


def render_starry_layer():
    st.markdown(
        """
        <div class="starfield">
            <span class="meteor"></span>
            <span class="meteor"></span>
            <span class="meteor"></span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_welcome_css():
    sea_uri = image_data_uri("sea.png")
    sea_layer = (
        f"linear-gradient(90deg, rgba(2,8,23,0.34), rgba(2,8,23,0.72)), url('{sea_uri}')"
        if sea_uri
        else "radial-gradient(circle at 50% 10%, rgba(125,211,252,0.35), transparent 30%), linear-gradient(145deg, #020617 0%, #082f49 46%, #0f766e 100%)"
    )

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {sea_layer};
            background-size: cover;
            background-position: center;
            color: #f8fdff;
            font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;
        }}

        header[data-testid="stHeader"],
        [data-testid="stHeader"],
        #MainMenu,
        footer {{
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
        }}

        section[data-testid="stSidebar"] {{
            display: none;
        }}

        .block-container {{
            max-width: none;
            padding: 0;
        }}

        .welcome-wrap {{
            position: relative;
            min-height: 100vh;
            display: flex;
            align-items: center;
            padding: 7vh 8vw;
            overflow: hidden;
        }}

        .welcome-wrap::before {{
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            background: linear-gradient(180deg, rgba(255,255,255,0.12), transparent 24%, rgba(2,8,23,0.22) 100%);
            mix-blend-mode: screen;
            opacity: 0.34;
        }}

        .welcome-panel {{
            position: relative;
            z-index: 2;
            width: min(760px, 92vw);
            border: 1px solid rgba(186, 240, 255, 0.30);
            border-radius: 28px;
            padding: 42px 44px;
            background:
                linear-gradient(135deg, rgba(255,255,255,0.22), rgba(255,255,255,0.08)),
                linear-gradient(115deg, rgba(14,165,233,0.22), rgba(2,6,23,0.38));
            box-shadow: 0 34px 110px rgba(0, 10, 30, 0.48), inset 0 1px 0 rgba(255,255,255,0.30);
            backdrop-filter: blur(18px);
        }}

        .welcome-kicker {{
            width: fit-content;
            border: 1px solid rgba(186,240,255,0.34);
            border-radius: 999px;
            padding: 8px 14px;
            color: #bff6ff;
            background: rgba(255,255,255,0.09);
            font-size: 13px;
            margin-bottom: 18px;
        }}

        .welcome-title {{
            margin: 0;
            font-size: clamp(42px, 6vw, 76px);
            line-height: 1.04;
            font-weight: 900;
            letter-spacing: 0;
            color: #ffffff;
            text-shadow: 0 8px 44px rgba(125, 211, 252, 0.48);
        }}

        .welcome-copy {{
            max-width: 620px;
            margin: 20px 0 32px;
            color: rgba(235, 252, 255, 0.84);
            font-size: 17px;
            line-height: 1.8;
        }}

        div[data-testid="stButton"] button {{
            border: 1px solid rgba(186,240,255,0.46);
            border-radius: 999px;
            padding: 0.78rem 1.6rem;
            color: #031826;
            background: linear-gradient(90deg, #a5f3fc, #99f6e4, #fef3c7);
            font-weight: 800;
            box-shadow: 0 18px 58px rgba(45, 212, 191, 0.30);
        }}

        div[data-testid="stButton"] button:hover {{
            border-color: rgba(255,255,255,0.78);
            color: #020617;
            transform: translateY(-1px);
        }}

        .starfield {{
            position: fixed;
            inset: 0;
            pointer-events: none;
            overflow: hidden;
            z-index: 1;
        }}

        .starfield::before,
        .starfield::after {{
            content: "";
            position: absolute;
            inset: -10%;
            background-image:
                radial-gradient(circle, rgba(255,255,255,0.95) 0 1px, transparent 1.7px),
                radial-gradient(circle, rgba(125,211,252,0.78) 0 1px, transparent 1.8px);
            background-size: 120px 120px, 210px 210px;
            background-position: 8px 18px, 72px 96px;
            opacity: 0.42;
            animation: starDrift 44s linear infinite;
        }}

        .starfield::after {{
            opacity: 0.22;
            animation-duration: 72s;
            animation-direction: reverse;
        }}

        .meteor {{
            position: fixed;
            top: -12vh;
            left: 16vw;
            width: 160px;
            height: 2px;
            border-radius: 999px;
            opacity: 0;
            transform: rotate(-28deg);
            background: linear-gradient(90deg, rgba(255,255,255,0), rgba(255,255,255,0.96), rgba(125,211,252,0.9));
            box-shadow: 0 0 20px rgba(125,211,252,0.72);
            animation: meteorFall 7.8s linear infinite;
        }}

        .meteor:nth-child(2) {{
            left: 48vw;
            width: 210px;
            animation-delay: 2.4s;
            animation-duration: 9s;
        }}

        .meteor:nth-child(3) {{
            left: 82vw;
            width: 140px;
            animation-delay: 5.1s;
            animation-duration: 9.6s;
        }}

        @keyframes starDrift {{
            from {{ transform: translate3d(0, 0, 0); }}
            to {{ transform: translate3d(-90px, 70px, 0); }}
        }}

        @keyframes meteorFall {{
            0%, 14% {{ opacity: 0; transform: translate3d(0, 0, 0) rotate(-28deg); }}
            18% {{ opacity: 1; }}
            34% {{ opacity: 0; transform: translate3d(-46vw, 64vh, 0) rotate(-28deg); }}
            100% {{ opacity: 0; transform: translate3d(-46vw, 64vh, 0) rotate(-28deg); }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_detection_css():
    sea3_uri = image_data_uri("sea3.png")
    sea3_layer = (
        f"linear-gradient(180deg, rgba(2,6,23,0.50), rgba(2,6,23,0.82)), url('{sea3_uri}')"
        if sea3_uri
        else "radial-gradient(circle at 50% -10%, rgba(37,99,235,0.28), transparent 32%), linear-gradient(180deg, #020617 0%, #07111f 36%, #081c2e 72%, #020617 100%)"
    )

    css = """
        <style>
        :root {
            --panel: rgba(5, 16, 35, 0.70);
            --line: rgba(125, 211, 252, 0.28);
            --text: #f4fcff;
            --muted: rgba(226, 247, 255, 0.78);
            --cyan: #84f1ff;
            --mint: #9df7cf;
            --pearl: #fff0bd;
        }

        .stApp {
            color: var(--text);
            font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;
            background: __SEA3_LAYER__;
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }

        header[data-testid="stHeader"],
        [data-testid="stHeader"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
        }

        section[data-testid="stSidebar"] {
            display: none !important;
        }

        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            background: linear-gradient(180deg, rgba(255,255,255,0.07), transparent 20%, rgba(2,6,23,0.34) 100%);
            mix-blend-mode: screen;
            opacity: 0.30;
        }

        .block-container {
            position: relative;
            z-index: 1;
            max-width: 1480px;
            padding-top: 1rem;
            padding-bottom: 3rem;
        }

        .main-title {
            position: relative;
            overflow: hidden;
            padding: 30px 32px;
            border: 1px solid var(--line);
            border-radius: 22px;
            background:
                linear-gradient(135deg, rgba(255,255,255,0.16), rgba(255,255,255,0.05)),
                linear-gradient(95deg, rgba(14,165,233,0.18), rgba(2,6,23,0.56));
            box-shadow: 0 26px 90px rgba(0, 10, 30, 0.44), inset 0 1px 0 rgba(255,255,255,0.20);
            backdrop-filter: blur(18px);
            margin-bottom: 22px;
        }

        .main-title h1 {
            margin: 0;
            font-size: clamp(30px, 4vw, 50px);
            line-height: 1.1;
            font-weight: 900;
            color: #ffffff;
            letter-spacing: 0;
            text-shadow: 0 4px 30px rgba(125,211,252,0.38);
        }

        .main-title p {
            max-width: 900px;
            margin: 11px 0 0;
            color: var(--muted);
            font-size: 15px;
        }

        .control-panel {
            border: 1px solid rgba(125,211,252,0.28);
            border-radius: 20px;
            padding: 20px 22px 18px;
            margin: 0 0 24px;
            background:
                linear-gradient(135deg, rgba(255,255,255,0.15), rgba(255,255,255,0.05)),
                radial-gradient(circle at 88% 10%, rgba(45,212,191,0.18), transparent 34%);
            box-shadow: 0 20px 68px rgba(0, 10, 30, 0.30), inset 0 1px 0 rgba(255,255,255,0.20);
            backdrop-filter: blur(16px);
        }

        .control-panel-title {
            margin: 0 0 6px;
            color: #ffffff;
            font-size: 19px;
            font-weight: 900;
        }

        .control-panel-desc {
            margin: 0 0 14px;
            color: var(--muted);
            font-size: 13px;
            line-height: 1.65;
        }

        .stFileUploader {
            border: 1px dashed rgba(125,211,252,0.42);
            border-radius: 16px;
            padding: 12px;
            background: rgba(255,255,255,0.07);
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="base-input"] {
            border-radius: 14px;
            background: rgba(255,255,255,0.08);
            border-color: rgba(125,211,252,0.28);
        }

        label,
        p,
        span {
            color: rgba(244, 252, 255, 0.92);
        }

        .metric-row {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 14px;
            margin: 12px 0 24px;
        }

        .metric-card {
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 16px 18px;
            background: linear-gradient(145deg, rgba(255,255,255,0.14), rgba(255,255,255,0.05));
            box-shadow: 0 18px 54px rgba(0, 10, 30, 0.30);
            backdrop-filter: blur(14px);
        }

        .metric-card .label {
            color: var(--muted);
            font-size: 13px;
            margin-bottom: 7px;
        }

        .metric-card .value {
            font-size: clamp(18px, 2vw, 30px);
            line-height: 1;
            font-weight: 900;
            overflow-wrap: anywhere;
        }

        .metric-card:nth-child(1) .value { color: var(--cyan); }
        .metric-card:nth-child(2) .value { color: var(--mint); }
        .metric-card:nth-child(3) .value { color: var(--pearl); }

        .result-heading {
            margin: 26px 0 16px;
            border: 1px solid rgba(125,211,252,0.26);
            border-radius: 18px;
            padding: 18px 20px;
            background:
                linear-gradient(135deg, rgba(255,255,255,0.13), rgba(255,255,255,0.05)),
                radial-gradient(circle at 94% 4%, rgba(45,212,191,0.16), transparent 34%);
            box-shadow: 0 18px 58px rgba(0, 10, 30, 0.22);
            backdrop-filter: blur(14px);
        }

        .result-heading h2 {
            margin: 0;
            color: #ffffff;
            font-size: 24px;
            font-weight: 900;
            letter-spacing: 0;
        }

        .result-heading p {
            margin: 8px 0 0;
            color: var(--muted);
            font-size: 14px;
        }

        div[data-testid="stImage"] {
            border: 1px solid rgba(125,211,252,0.28);
            border-radius: 18px;
            overflow: hidden;
            background: rgba(255,255,255,0.06);
            box-shadow: 0 18px 62px rgba(0, 10, 30, 0.34);
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(125,211,252,0.25);
            border-radius: 16px;
            overflow: hidden;
            box-shadow: 0 18px 58px rgba(0, 10, 30, 0.26);
        }

        .starfield {
            position: fixed;
            inset: 0;
            pointer-events: none;
            overflow: hidden;
            z-index: 0;
        }

        .starfield::before,
        .starfield::after {
            content: "";
            position: absolute;
            inset: -10%;
            background-image:
                radial-gradient(circle, rgba(255,255,255,0.92) 0 1px, transparent 1.7px),
                radial-gradient(circle, rgba(125,211,252,0.72) 0 1px, transparent 1.8px);
            background-size: 130px 130px, 220px 220px;
            opacity: 0.28;
            animation: starDrift 50s linear infinite;
        }

        .starfield::after {
            opacity: 0.16;
            animation-duration: 74s;
            animation-direction: reverse;
        }

        .meteor {
            position: fixed;
            top: -12vh;
            left: 18vw;
            width: 160px;
            height: 2px;
            border-radius: 999px;
            opacity: 0;
            transform: rotate(-28deg);
            background: linear-gradient(90deg, rgba(255,255,255,0), rgba(255,255,255,0.92), rgba(125,211,252,0.86));
            box-shadow: 0 0 20px rgba(125,211,252,0.62);
            animation: meteorFall 8s linear infinite;
        }

        .meteor:nth-child(2) {
            left: 52vw;
            width: 210px;
            animation-delay: 2.6s;
            animation-duration: 9.2s;
        }

        .meteor:nth-child(3) {
            left: 84vw;
            width: 140px;
            animation-delay: 5.4s;
            animation-duration: 9.8s;
        }

        @keyframes starDrift {
            from { transform: translate3d(0, 0, 0); }
            to { transform: translate3d(-90px, 70px, 0); }
        }

        @keyframes meteorFall {
            0%, 14% { opacity: 0; transform: translate3d(0, 0, 0) rotate(-28deg); }
            18% { opacity: 1; }
            34% { opacity: 0; transform: translate3d(-46vw, 64vh, 0) rotate(-28deg); }
            100% { opacity: 0; transform: translate3d(-46vw, 64vh, 0) rotate(-28deg); }
        }

        @media (max-width: 800px) {
            .metric-row {
                grid-template-columns: 1fr;
            }
            .main-title {
                padding: 22px 20px;
            }
        }
        </style>
        """

    st.markdown(
        css.replace("__SEA3_LAYER__", sea3_layer),
        unsafe_allow_html=True,
    )


def render_welcome_page():
    load_welcome_css()
    render_starry_layer()

    st.markdown(
        """
        <div class="welcome-wrap">
            <div class="welcome-panel">
                <div class="welcome-kicker">Underwater Vision System</div>
                <h1 class="welcome-title">水下鱼类目标检测</h1>
                <p class="welcome-copy">
                    面向复杂海洋场景的智能检测系统，融合图像增强、YOLOv8 推理与高召回补检策略，
                    帮助识别密集鱼群、遮挡目标与低质量水下画面中的鱼类目标。
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, button_col, _ = st.columns([1, 1, 3])
    with button_col:
        if st.button("进入检测系统", use_container_width=True):
            st.session_state.enter_detection = True
            st.rerun()


def render_detection_page():
    load_detection_css()
    render_starry_layer()
    detector = load_detector()
    selected_classes = list(detector.names.keys()) if isinstance(detector.names, dict) else list(range(len(detector.names)))

    st.markdown(
        """
        <div class="main-title">
            <h1>水下鱼类目标检测系统</h1>
            <p>融合图像增强、多尺度推理与召回补检，在深蓝海洋场景中稳定识别鱼群目标。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("上传图片", type=["jpg", "jpeg", "png"])
    mode = "高召回鱼群"
    detect_input = "原图+增强图"
    conf = 0.25
    imgsz = 1280

    render_category_intro(detector)

    if uploaded_file is None:
        return

    with st.spinner("正在检测中，请等待..."):
        pil_img = Image.open(uploaded_file)
        original_bgr = pil_to_bgr(pil_img)
        enhanced_bgr = enhance_image(original_bgr)

        original_quality = calculate_image_quality(original_bgr)
        enhanced_quality = calculate_image_quality(enhanced_bgr)

        result_image, detections = run_detection(
            detector=detector,
            original_bgr=original_bgr,
            enhanced_bgr=enhanced_bgr,
            detect_input=detect_input,
            mode=mode,
            conf=conf,
            imgsz=imgsz,
            selected_classes=selected_classes,
        )

        report = generate_agent_report(
            detections=detections,
            original_quality=original_quality,
            enhanced_quality=enhanced_quality,
        )
        uploaded_output_path, detected_output_path = save_detection_outputs(uploaded_file, result_image)

    st.session_state.result_payload = {
        "original_bgr": original_bgr,
        "enhanced_bgr": enhanced_bgr,
        "result_image": result_image,
        "detections": detections,
        "report": report,
        "uploaded_output_path": str(uploaded_output_path),
        "detected_output_path": str(detected_output_path),
    }
    st.session_state.page = "result"
    st.rerun()


def render_result_page():
    load_detection_css()
    render_starry_layer()

    payload = st.session_state.get("result_payload")
    if not payload:
        st.session_state.page = "detect"
        st.rerun()

    original_bgr = payload["original_bgr"]
    enhanced_bgr = payload["enhanced_bgr"]
    result_image = payload["result_image"]
    detections = payload["detections"]
    report = payload["report"]
    uploaded_output_path = payload["uploaded_output_path"]
    detected_output_path = payload["detected_output_path"]

    detected_category_names = sorted(
        {FISH_CATEGORY_CN.get(item["class_name"], item["class_name"]) for item in detections}
    )
    detected_category_text = "、".join(detected_category_names) if detected_category_names else "未检测到类别"

    st.markdown(
        """
        <div class="result-heading">
            <h2>检测结果</h2>
            <p>以下结果基于系统自动增强与稳健推理策略生成。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stat_col1, stat_col2 = st.columns(2)
    with stat_col1:
        st.metric("检测类别", detected_category_text)
    with stat_col2:
        st.metric("检测数量", len(detections))

    st.caption(f"已同步保存：{uploaded_output_path}；{detected_output_path}")

    st.markdown("## 原图 vs 增强图")
    c1, c2 = st.columns(2)

    with c1:
        st.image(bgr_to_rgb(original_bgr), caption="原图", use_container_width=True)

    with c2:
        st.image(bgr_to_rgb(enhanced_bgr), caption="增强图", use_container_width=True)

    st.markdown("## 检测结果图")
    st.image(bgr_to_rgb(result_image), caption="检测结果", use_container_width=True)

    st.markdown("## 检测表格")

    if detections:
        image_area = float(original_bgr.shape[0] * original_bgr.shape[1])
        df = pd.DataFrame(
            [
                {
                    "类别": d["class_name"],
                    "来源": d.get("source", "主检"),
                    "置信度": round(d["confidence"], 4),
                    "面积占比": round(
                        ((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1])) / image_area,
                        4,
                    ),
                    "x1": round(d["bbox"][0], 1),
                    "y1": round(d["bbox"][1], 1),
                    "x2": round(d["bbox"][2], 1),
                    "y2": round(d["bbox"][3], 1),
                }
                for d in detections
            ]
        )
        st.dataframe(df, use_container_width=True)
    else:
        st.warning("未检测到目标。可以尝试降低置信度阈值，或切换为高召回鱼群模式。")

    st.markdown("## Agent 分析")
    st.markdown(report)

    if st.button("返回上传检测页", use_container_width=True):
        st.session_state.result_payload = None
        st.session_state.page = "detect"
        st.rerun()


def main():
    if "enter_detection" not in st.session_state:
        st.session_state.enter_detection = False
    if "page" not in st.session_state:
        st.session_state.page = "detect"

    if not st.session_state.enter_detection:
        st.session_state.page = "detect"
        st.session_state.result_payload = None
        render_welcome_page()
    elif st.session_state.page == "result":
        render_result_page()
    else:
        render_detection_page()


if __name__ == "__main__":
    main()

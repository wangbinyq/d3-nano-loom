"""Deterministic synthetic cases. No files, fonts, user traffic or network inputs."""

import base64
from io import BytesIO

from PIL import Image, ImageDraw


def image(color, *, size=(256, 256), circle=None, fmt="PNG"):
    canvas = Image.new("RGB", size, color)
    if circle:
        x, y = (size[0] // 4 if circle == "left" else 3 * size[0] // 4), size[1] // 2
        ImageDraw.Draw(canvas).ellipse((x - 55, y - 55, x + 55, y + 55), fill="red")
    buf = BytesIO()
    canvas.save(buf, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def choice(instructions, *keys):
    return dict(type="choice", instructions=instructions, criteria=dict.fromkeys(keys))


def noul(instructions):
    return dict(type="noul", instructions=instructions)


def score(instructions, *levels):
    return dict(type="score", instructions=instructions, criteria=list(levels))


def request(state, **questions):
    return dict(state=state, questions=questions)


def length_case(repeats):
    return request(
        "Log:" + " item" * repeats + " FINAL STATUS: CLOSED.",
        closed=noul("Is the final status closed?"),
    )


def corpus():
    colors = choice("Which color fills this image?", "red", "green", "blue")
    direction = choice("Where is the red circle?", "left", "right")
    red, blue = image("red"), image("blue")
    data = {
        "en": request("The venue is fully booked.", seats=noul("Are any seats still available?")),
        "zh": request(
            "今天下午的列车因大雪取消，旅客希望改签到明天。",
            route=choice("请选择最相关的业务。", "餐饮", "出行", "娱乐", "住宿"),
        ),
        "array": request(
            [{"sku": "K1", "stock": 0}, {"sku": "Q2", "stock": 5}],
            restock=choice("Which item is sold out?", "Q2", "K1"),
        ),
        "custom": request(
            "音箱可以连接，但偶尔没有声音。",
            fault=dict(
                type="noul",
                instructions="是否需要排查故障？",
                criteria={"true": "需要排查", "false": "功能正常"},
            ),
        ),
        "score": request(
            "Arrival was on time. The packaging was slightly dented.",
            rating=score("Rate this delivery.", "terrible", "poor", "okay", "good", "excellent"),
        ),
        "object2": request(
            {"ticket": {"note": "发票重复扣款", "status": "open"}, "n": 2},
            route=dict(type="choice", criteria={"support": "技术支持", "payment": "账单"}),
            urgency=score("Rate urgency", "normal", "high", "critical"),
        ),
        "mixed3": request(
            "A parcel was delivered to the wrong door. Please send help today.",
            route=choice("Choose a queue.", "orders", "delivery", "invoices"),
            lost=noul("Was the parcel delivered as intended?"),
            timing=score("How soon?", "next month", "next week", "today"),
        ),
        "empty": request(None, empty=noul("Is the state empty?")),
        "many": request(
            "Selected bin: tray 31", tray=choice("Which bin?", *(f"tray {i}" for i in range(36)))
        ),
        "mid": length_case(256),
        "long": length_case(1024),
        "longer": length_case(2048),
        "no_image": request("Identify the background.", color=colors),
        "red": dict(request("Identify the background.", color=colors), images=[red]),
        "blue": dict(request("Identify the background.", color=colors), images=[blue]),
        "left": dict(
            request("Look at the picture.", side=direction),
            images=[image("white", size=(384, 256), circle="left")],
        ),
        "right": dict(
            request("Look at the picture.", side=direction),
            images=[image("white", size=(384, 256), circle="right")],
        ),
        "two_images": dict(
            request(None, last=choice("Color of the second picture?", "red", "blue")),
            images=[red, blue],
        ),
        "image2": dict(
            request(
                "检查图片",
                color=choice("图片主要是什么颜色？", "绿色", "红色", "蓝色"),
                blue=noul("Is the picture mostly blue?"),
            ),
            images=[blue],
        ),
    }
    return data


def invalid():
    c = request("sample", test=noul("Is this a sample?"))
    return {
        "missing_state": {"questions": c["questions"]},
        "empty_questions": request("a"),
        "bad_type": request("a", q={"type": "other"}),
        "empty_choice": request("a", q=choice("select")),
        "choice256": request("a", q=choice("select", *map(str, range(256)))),
        "score1": request("a", q=score("rate", "one")),
        "score11": request("a", q=score("rate", *map(str, range(11)))),
        "bad_noul": request("a", q=dict(type="noul", criteria=[])),
        "image_url": dict(c, images=["invalid-image"]),
        "image_bytes": dict(c, images=["data:image/png;base64,AAAA"]),
        "nine_images": dict(c, images=[image("blue")] * 9),
    }

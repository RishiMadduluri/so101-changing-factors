"""How a setting is written for people."""
def label(axis, x, short=False):
    x = float(x); v = f"{x:g}"
    if short: return {"position": f"{v} cm", "light": f"{100 * x:.0f}%", "colour": f"{v} K", "payload": f"{v} g"}.get(axis, f"{v}°")
    return {"position": "as trained" if x == 0 else f"brick {v} cm off", "rotation": "as trained" if x == 0 else f"brick turned {v}°", "camera": "as trained" if x == 0 else f"camera moved {v}°", "light": "as trained" if x == 1 else f"{100 * x:.0f}% brightness", "colour": "as trained" if x == 6500 else f"{v} K light",
            "payload": "as trained" if x == 0 else f"{v} g added", "calibration": "as trained" if x == 0 else f"joint reads {v}° off", "start": "as trained" if x == 0 else f"starts {v}° off"}[axis]

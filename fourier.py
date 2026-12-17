import ast
import bisect
import math
import re
import tkinter as tk
from tkinter import ttk

TWO_PI = 2.0 * math.pi
DRAW_YMAX = 1.25
MAX_HARMONIC_LIMIT = 2001

_NUMBER_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_ROW_RE = re.compile(
    r"^\s*(\d+)\s*[,;\s]+\s*(" + _NUMBER_RE + r")\s*[,;\s]+\s*(" + _NUMBER_RE + r")\s*$"
)
_C0_RE = re.compile(
    r"^\s*(?:c0|dc|constant|offset)\s*(?:=|:|\s)\s*(" + _NUMBER_RE + r")\s*$",
    re.IGNORECASE,
)


def _normalise_number(value):
    value = float(value)
    if value == 0.0:
        return 0.0
    return value


def _fourier_coefficients_for_harmonics(points, harmonics):
    cleaned = sorted(
        ((float(t), float(y)) for t, y in points if math.isfinite(t) and math.isfinite(y)),
        key=lambda p: p[0],
    )
    if len(cleaned) < 2:
        raise ValueError("Not enough points to analyse.")

    meta = []
    for n in harmonics:
        omega = TWO_PI * n
        inv_w = 1.0 / omega
        meta.append((n, omega, inv_w, inv_w * inv_w))
    cos_sums = [0.0] * len(meta)
    sin_sums = [0.0] * len(meta)
    c0 = 0.0

    for (t0, y0), (t1, y1) in zip(cleaned, cleaned[1:]):
        dt = t1 - t0
        if dt <= 0.0:
            continue
        c0 += 0.5 * (y0 + y1) * dt
        slope = (y1 - y0) / dt
        for index, (_n, omega, inv_w, inv_w2) in enumerate(meta):
            theta0 = omega * t0
            theta_d = omega * dt
            sin_d = math.sin(theta_d)
            cos_d = math.cos(theta_d)
            i_cos = sin_d * inv_w
            i_sin = (1.0 - cos_d) * inv_w
            iu_cos = dt * sin_d * inv_w + (cos_d - 1.0) * inv_w2
            iu_sin = -dt * cos_d * inv_w + sin_d * inv_w2
            a_part = y0 * i_cos + slope * iu_cos
            b_part = y0 * i_sin + slope * iu_sin
            cos_t0 = math.cos(theta0)
            sin_t0 = math.sin(theta0)
            cos_sums[index] += cos_t0 * a_part - sin_t0 * b_part
            sin_sums[index] += sin_t0 * a_part + cos_t0 * b_part

    coeffs = [
        (n, _normalise_number(2.0 * cos_sums[index]), _normalise_number(2.0 * sin_sums[index]))
        for index, (n, _omega, _inv_w, _inv_w2) in enumerate(meta)
    ]
    return _normalise_number(c0), coeffs


def fourier_coefficients(points, max_harmonic):
    if max_harmonic < 1:
        raise ValueError("Maximum harmonic must be at least 1.")
    if max_harmonic > MAX_HARMONIC_LIMIT:
        raise ValueError("Maximum harmonic must be at most %d." % MAX_HARMONIC_LIMIT)
    odd_harmonics = list(range(1, int(max_harmonic) + 1, 2))
    return _fourier_coefficients_for_harmonics(points, odd_harmonics)


def fourier_coefficients_full(points, max_harmonic):
    if max_harmonic < 1:
        raise ValueError("Maximum harmonic must be at least 1.")
    if max_harmonic > MAX_HARMONIC_LIMIT:
        raise ValueError("Maximum harmonic must be at most %d." % MAX_HARMONIC_LIMIT)
    return _fourier_coefficients_for_harmonics(points, list(range(1, int(max_harmonic) + 1)))


def evaluate_series(c0, coeffs, x):
    total = c0
    for n, a_n, b_n in coeffs:
        total += a_n * math.cos(n * x) + b_n * math.sin(n * x)
    return total


def sample_coefficient_series(c0, coeffs, count=None):
    if count is None:
        max_n = max((n for n, _, _ in coeffs), default=1)
        count = max(2001, min(12001, 4 * max_n + 1))
    count = max(2, int(count))
    points = []
    for i in range(count):
        t = i / (count - 1)
        x = TWO_PI * t
        points.append((t, evaluate_series(c0, coeffs, x)))
    return points


LINK_PREAMBLE_BYTE = 0xAA
LINK_STOP_BYTE = 0x55
LINK_MODE_FULL = 0
LINK_MODE_ODD_SINE = 1
LINK_MODE_ODD_COSINE = 2
LINK_MODE_ODD_FULL = 3
LINK_MODE_LABELS = {
    LINK_MODE_FULL: "full Fourier",
    LINK_MODE_ODD_SINE: "odd sine series",
    LINK_MODE_ODD_COSINE: "odd cosine series",
    LINK_MODE_ODD_FULL: "odd full anti-periodic",
}
LINK_CANDIDATES = (
    (LINK_MODE_FULL, 7),
    (LINK_MODE_ODD_SINE, 15),
    (LINK_MODE_ODD_COSINE, 15),
    (LINK_MODE_ODD_FULL, 8),
)
LINK_MAX_CANDIDATE_HARMONIC = 29
LINK_SCALE_MIN = 0.01
LINK_SCALE_MAX = 100.0
LINK_SCALE_STEPS = 254.0


def _coefficient_width(harmonic):
    return 6 if harmonic <= 3 else 5


def _mode_harmonics(mode, n):
    if mode == LINK_MODE_FULL:
        return list(range(1, int(n) + 1))
    return list(range(1, 2 * int(n), 2))


def _payload_bit_count(mode, n):
    total = 6
    for harmonic in _mode_harmonics(mode, n):
        width = _coefficient_width(harmonic)
        if mode in (LINK_MODE_ODD_SINE, LINK_MODE_ODD_COSINE):
            total += width
        else:
            total += 2 * width
    return total


def _encode_scale(value):
    if value <= 0.0 or not math.isfinite(value):
        return 0
    clamped = min(LINK_SCALE_MAX, max(LINK_SCALE_MIN, value))
    ratio = math.log(clamped / LINK_SCALE_MIN) / math.log(LINK_SCALE_MAX / LINK_SCALE_MIN)
    code = 1 + int(round(ratio * LINK_SCALE_STEPS))
    return max(1, min(255, code))


def _decode_scale(code):
    if code == 0:
        return 0.0
    return LINK_SCALE_MIN * (LINK_SCALE_MAX / LINK_SCALE_MIN) ** ((code - 1) / LINK_SCALE_STEPS)


def _encode_coefficient_bits(value, scale, width):
    sign = 1 if value < 0.0 else 0
    magnitude_bits = width - 1
    levels = (1 << magnitude_bits) - 1
    if scale <= 0.0:
        magnitude = 0
    else:
        magnitude = int(round(min(1.0, abs(value) / scale) * levels))
    if magnitude <= 0:
        sign = 0
        magnitude = 0
    magnitude = min(levels, magnitude)
    bits = [sign]
    for shift in range(magnitude_bits - 1, -1, -1):
        bits.append((magnitude >> shift) & 1)
    return bits


def _decode_coefficient_bits(bits, index, width, scale):
    sign = bits[index]
    magnitude_bits = width - 1
    magnitude = 0
    for offset in range(magnitude_bits):
        magnitude = (magnitude << 1) | bits[index + 1 + offset]
    new_index = index + width
    if scale <= 0.0 or magnitude == 0:
        return 0.0, new_index
    levels = (1 << magnitude_bits) - 1
    value = (magnitude / levels) * scale
    return (-value if sign else value), new_index


def _bytes_to_bits(data):
    return "".join(format(byte, "08b") for byte in data)


def _bits_to_bytes(bits):
    padded = list(bits)
    while len(padded) % 8:
        padded.append(0)
    out = []
    for i in range(0, len(padded), 8):
        byte = 0
        for bit in padded[i:i + 8]:
            byte = (byte << 1) | bit
        out.append(byte)
    return out


def _clean_bitstream(text):
    if not text:
        raise ValueError("Type or paste the binary stream first.")
    cleaned = "".join(ch for ch in text if not ch.isspace())
    if not cleaned:
        raise ValueError("Type or paste the binary stream first.")
    invalid = sorted({ch for ch in cleaned if ch not in "01"})
    if invalid:
        raise ValueError("Binary stream contains non-binary characters: %s" % " ".join(invalid))
    if len(cleaned) % 8 != 0:
        raise ValueError(
            "Binary stream has %d bits; expected a whole number of 8-bit bytes." % len(cleaned)
        )
    return [int(cleaned[i:i + 8], 2) for i in range(0, len(cleaned), 8)]


def crc8_bytes(data):
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def _series_for_mode(coeff_map, mode, n):
    series = []
    for harmonic in _mode_harmonics(mode, n):
        a_n, b_n = coeff_map.get(harmonic, (0.0, 0.0))
        if mode == LINK_MODE_ODD_SINE:
            a_n = 0.0
        elif mode == LINK_MODE_ODD_COSINE:
            b_n = 0.0
        series.append((harmonic, a_n, b_n))
    return series


def _encode_mode(points, coeff_map, c0, mode, n, rmse_count=1001):
    series = _series_for_mode(coeff_map, mode, n)
    peak = abs(c0)
    for _harmonic, a_n, b_n in series:
        peak = max(peak, abs(a_n), abs(b_n))
    scale_code = _encode_scale(peak)
    scale = _decode_scale(scale_code)

    payload_bits = _encode_coefficient_bits(c0, scale, 6)
    for harmonic, a_n, b_n in series:
        width = _coefficient_width(harmonic)
        if mode == LINK_MODE_ODD_SINE:
            payload_bits.extend(_encode_coefficient_bits(b_n, scale, width))
        elif mode == LINK_MODE_ODD_COSINE:
            payload_bits.extend(_encode_coefficient_bits(a_n, scale, width))
        else:
            payload_bits.extend(_encode_coefficient_bits(a_n, scale, width))
            payload_bits.extend(_encode_coefficient_bits(b_n, scale, width))

    expected_bits = _payload_bit_count(mode, n)
    if len(payload_bits) != expected_bits:
        raise ValueError("Internal encoding error: payload length mismatch.")

    header = ((mode & 0x03) << 6) | (int(n) & 0x3F)
    payload_bytes = _bits_to_bytes(payload_bits)
    body = [header, scale_code] + payload_bytes
    packet = [LINK_PREAMBLE_BYTE] + body + [crc8_bytes(body), LINK_STOP_BYTE]
    bits = _bytes_to_bits(packet)

    payload_bit_text = _bytes_to_bits(payload_bytes)[:expected_bits]
    quantized_c0, quantized_coeffs = _decode_payload_bits(payload_bit_text, mode, n, scale)
    rmse = compute_rmse(points, quantized_c0, quantized_coeffs, count=rmse_count)
    return {
        "mode": mode,
        "mode_label": LINK_MODE_LABELS[mode],
        "n": n,
        "scale": scale,
        "scale_code": scale_code,
        "c0": quantized_c0,
        "coeffs": quantized_coeffs,
        "rmse": rmse,
        "bytes": packet,
        "bits": bits,
        "bit_count": len(bits),
        "byte_count": len(packet),
        "grouped_bits": " ".join(bits[i:i + 8] for i in range(0, len(bits), 8)),
    }


def _decode_payload_bits(bit_text, mode, n, scale):
    bits = [int(b) for b in bit_text]
    index = 0
    c0, index = _decode_coefficient_bits(bits, index, 6, scale)
    coeffs = []
    for harmonic in _mode_harmonics(mode, n):
        width = _coefficient_width(harmonic)
        if mode == LINK_MODE_ODD_SINE:
            b_n, index = _decode_coefficient_bits(bits, index, width, scale)
            a_n = 0.0
        elif mode == LINK_MODE_ODD_COSINE:
            a_n, index = _decode_coefficient_bits(bits, index, width, scale)
            b_n = 0.0
        else:
            a_n, index = _decode_coefficient_bits(bits, index, width, scale)
            b_n, index = _decode_coefficient_bits(bits, index, width, scale)
        coeffs.append((harmonic, a_n, b_n))
    return _normalise_number(c0), coeffs


def encode_periodic_graph(points):
    if len(points) < 2:
        raise ValueError("Draw a graph with at least two points first.")
    unique_t = sorted({round(float(t), 9) for t, _y in points})
    if len(unique_t) < 2 or unique_t[-1] - unique_t[0] < 1e-4:
        raise ValueError("The graph needs width along the x-axis.")
    c0, full_coeffs = fourier_coefficients_full(points, LINK_MAX_CANDIDATE_HARMONIC)
    coeff_map = {n: (a_n, b_n) for n, a_n, b_n in full_coeffs}
    candidates = []
    for mode, n in LINK_CANDIDATES:
        candidates.append(_encode_mode(points, coeff_map, c0, mode, n))
    best = min(candidates, key=lambda item: (round(item["rmse"], 12), item["byte_count"], item["mode"]))
    best["rating"] = "%.6g" % best["rmse"]
    return best


def decode_bitstream(text):
    data = _clean_bitstream(text)
    position = 0
    preamble_count = 0
    while position < len(data) and data[position] == LINK_PREAMBLE_BYTE:
        position += 1
        preamble_count += 1
    if preamble_count == 0:
        raise ValueError("Missing calibration preamble 10101010 at the start of the stream.")
    if len(data) - position < 3:
        raise ValueError("Stream is too short to contain a header, scale and payload.")

    header = data[position]
    scale_code = data[position + 1]
    mode = (header >> 6) & 0x03
    n = header & 0x3F
    if mode not in LINK_MODE_LABELS:
        raise ValueError("Unsupported encoding mode %d." % mode)
    if n < 1:
        raise ValueError("Invalid harmonic count in header.")
    if n > 31:
        raise ValueError("Harmonic count in header is too large.")

    payload_bits = _payload_bit_count(mode, n)
    payload_bytes = (payload_bits + 7) // 8
    body_start = position
    payload_start = position + 2
    crc_index = payload_start + payload_bytes
    stop_index = crc_index + 1
    expected_bytes = stop_index + 1
    if len(data) < expected_bytes:
        raise ValueError(
            "Stream is too short: got %d bits, expected %d bits for this header."
            % (len(data) * 8, expected_bytes * 8)
        )
    if len(data) > expected_bytes:
        raise ValueError(
            "Stream length mismatch: got %d bits, expected %d bits for this header."
            % (len(data) * 8, expected_bytes * 8)
        )
    if data[stop_index] != LINK_STOP_BYTE:
        raise ValueError("Missing end marker 01010101 at the end of the stream.")
    received_crc = data[crc_index]
    computed_crc = crc8_bytes(data[body_start:crc_index])
    if received_crc != computed_crc:
        raise ValueError(
            "Checksum mismatch (got %02X, expected %02X). Re-check the transcribed bits."
            % (received_crc, computed_crc)
        )

    scale = _decode_scale(scale_code)
    payload_byte_values = data[payload_start:crc_index]
    payload_bit_string = _bytes_to_bits(payload_byte_values)[:payload_bits]
    c0, coeffs = _decode_payload_bits(payload_bit_string, mode, n, scale)
    total_bytes = len(data)
    return {
        "mode": mode,
        "mode_label": LINK_MODE_LABELS[mode],
        "n": n,
        "scale": scale,
        "scale_code": scale_code,
        "c0": c0,
        "coeffs": coeffs,
        "bytes": data,
        "bit_count": total_bytes * 8,
        "byte_count": total_bytes,
        "preamble_count": preamble_count,
    }


def _compact_expression(value):
    value = _normalise_number(value)
    text = repr(value)
    if "e" not in text and "E" not in text and "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def format_series(c0, coeffs):
    lines = [
        "# Odd-harmonic Fourier series, one cycle x in [0, 2*pi]",
        "# f(x) = c0 + sum over odd n of (a_n*cos(n*x) + b_n*sin(n*x))",
        "c0 = " + repr(_normalise_number(c0)),
        "# n    a_n                     b_n",
    ]
    for n, a_n, b_n in coeffs:
        lines.append("%d %s %s" % (n, repr(_normalise_number(a_n)), repr(_normalise_number(b_n))))
    expression = "f(x) = " + _compact_expression(c0)
    for n, a_n, b_n in coeffs:
        if a_n != 0.0:
            expression += " + (%s)*cos(%d*x)" % (_compact_expression(a_n), n)
        if b_n != 0.0:
            expression += " + (%s)*sin(%d*x)" % (_compact_expression(b_n), n)
    lines.append("")
    lines.append("# Expression form:")
    lines.append("# " + expression)
    return "\n".join(lines)


def parse_series(text):
    if not text or not text.strip():
        raise ValueError("Enter a series or coefficient table first.")
    non_comment = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            non_comment.append(line)
    if not non_comment:
        raise ValueError("Enter a series or coefficient table first.")

    c0 = 0.0
    rows = []
    bad_lines = []
    saw_table_syntax = False
    for line in non_comment:
        row_match = _ROW_RE.match(line)
        if row_match:
            saw_table_syntax = True
            n = int(row_match.group(1))
            a_n = float(row_match.group(2))
            b_n = float(row_match.group(3))
            if n < 1:
                raise ValueError("Harmonic numbers must be positive odd integers.")
            if n % 2 == 0:
                raise ValueError("Harmonic n=%d is even. Only odd harmonics are allowed." % n)
            if n > MAX_HARMONIC_LIMIT:
                raise ValueError("Harmonic n=%d is too large (maximum %d)." % (n, MAX_HARMONIC_LIMIT))
            rows.append((n, a_n, b_n))
            continue
        c0_match = _C0_RE.match(line)
        if c0_match:
            saw_table_syntax = True
            c0 = float(c0_match.group(1))
            continue
        bad_lines.append(line)

    if saw_table_syntax:
        if bad_lines:
            raise ValueError("Could not parse line: %s" % bad_lines[0])
        coeffs = {}
        for n, a_n, b_n in rows:
            if n in coeffs:
                raise ValueError("Harmonic n=%d is listed more than once." % n)
            coeffs[n] = (n, _normalise_number(a_n), _normalise_number(b_n))
        return _normalise_number(c0), [coeffs[n] for n in sorted(coeffs)]

    expression = " ".join(non_comment)
    return _evaluate_expression(expression)


_ALLOWED_FUNCS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": math.sqrt,
    "abs": abs,
}


def _evaluate_expression_ast(node, x_value):
    if isinstance(node, ast.Expression):
        return _evaluate_expression_ast(node.body, x_value)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise ValueError("Unsupported constant in expression.")
    if isinstance(node, ast.Name):
        if node.id == "x":
            return x_value
        if node.id == "pi":
            return math.pi
        if node.id == "tau":
            return TWO_PI
        if node.id == "e":
            return math.e
        raise ValueError("Unknown name '%s' in expression." % node.id)
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate_expression_ast(node.operand, x_value)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError("Unsupported unary operator in expression.")
    if isinstance(node, ast.BinOp):
        left = _evaluate_expression_ast(node.left, x_value)
        right = _evaluate_expression_ast(node.right, x_value)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0.0:
                raise ValueError("Division by zero in expression.")
            return left / right
        if isinstance(node.op, ast.Pow):
            return left ** right
        raise ValueError("Unsupported operator in expression.")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise ValueError("Only sin, cos, tan, sqrt and abs functions are allowed.")
        if len(node.args) != 1 or node.keywords:
            raise ValueError("Functions must take exactly one argument.")
        argument = _evaluate_expression_ast(node.args[0], x_value)
        try:
            return _ALLOWED_FUNCS[node.func.id](argument)
        except (ValueError, OverflowError) as exc:
            raise ValueError("Math error in expression: %s" % exc) from exc
    raise ValueError("Unsupported syntax in expression.")


def _evaluate_expression(expression):
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid expression: %s" % exc.msg) from exc
    if not any(isinstance(n, ast.Name) and n.id == "x" for n in ast.walk(tree)):
        try:
            raw_value = _evaluate_expression_ast(tree, 0.0)
        except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
            raise ValueError("Math error in expression: %s" % exc) from exc
        if not isinstance(raw_value, (int, float)) or not math.isfinite(raw_value):
            raise ValueError("Expression must produce a finite real number.")
        return _normalise_number(raw_value), []
    try:
        left = _evaluate_expression_ast(tree, 0.0)
        right = _evaluate_expression_ast(tree, TWO_PI)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Math error in expression: %s" % exc) from exc
    if not (
        isinstance(left, (int, float))
        and isinstance(right, (int, float))
        and math.isfinite(left)
        and math.isfinite(right)
    ):
        raise ValueError("Expression must produce finite real values.")
    tolerance = 1e-7 * max(1.0, abs(left), abs(right))
    if abs(left - right) > tolerance:
        raise ValueError(
            "Expression is not periodic over one cycle: f(0)=%.9g but f(2*pi)=%.9g."
            % (left, right)
        )
    return 0.0, _ExpressionSeries(tree)


class _ExpressionSeries:
    def __init__(self, tree):
        self.tree = tree


def sample_expression_series(tree, count=4001):
    points = []
    for i in range(count):
        t = i / (count - 1)
        try:
            y = _evaluate_expression_ast(tree, TWO_PI * t)
        except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
            raise ValueError("Math error while plotting: %s" % exc) from exc
        if not isinstance(y, (int, float)) or not math.isfinite(y):
            raise ValueError("Expression produced a non-finite or non-real value.")
        if abs(y) > 1e12:
            raise ValueError("Expression produced an extremely large value.")
        points.append((t, y))
    return points


def evaluate_polyline(points, t):
    if not points:
        return 0.0
    cleaned = sorted(points, key=lambda p: p[0])
    ts = [p[0] for p in cleaned]
    ys = [p[1] for p in cleaned]
    if t <= ts[0]:
        return ys[0]
    if t >= ts[-1]:
        return ys[-1]
    idx = bisect.bisect_right(ts, t)
    t0, t1 = ts[idx - 1], ts[idx]
    y0, y1 = ys[idx - 1], ys[idx]
    if t1 == t0:
        return y1
    return y0 + (y1 - y0) * ((t - t0) / (t1 - t0))


def compute_rmse(points, c0, coeffs, count=2001):
    total = 0.0
    for i in range(count):
        t = i / (count - 1)
        original = evaluate_polyline(points, t)
        rebuilt = evaluate_series(c0, coeffs, TWO_PI * t)
        difference = original - rebuilt
        total += difference * difference
    return math.sqrt(total / count)


class GraphCanvas(tk.Canvas):
    def __init__(self, parent, interactive=False, on_draw_end=None):
        super().__init__(
            parent,
            background="#ffffff",
            highlightthickness=1,
            highlightbackground="#c9d1d9",
            width=720,
            height=560,
        )
        self.interactive = interactive
        self.on_draw_end = on_draw_end
        self.points = []
        self.overlay = []
        self.drawing = False
        self.ymin = -DRAW_YMAX
        self.ymax = DRAW_YMAX
        self.fixed_ticks = [-1.0, -0.5, 0.0, 0.5, 1.0]
        self.auto_scale = not interactive
        self.bind("<Configure>", self._on_configure)
        if interactive:
            self.bind("<ButtonPress-1>", self._on_press)
            self.bind("<B1-Motion>", self._on_motion)
            self.bind("<ButtonRelease-1>", self._on_release)

    def _on_configure(self, _event):
        self.redraw()

    def _plot_rect(self):
        width = max(self.winfo_width(), 200)
        height = max(self.winfo_height(), 200)
        left = 66
        right = width - 22
        top = 22
        bottom = height - 42
        if right <= left + 20:
            right = left + 20
        if bottom <= top + 20:
            bottom = top + 20
        return left, top, right, bottom

    def _to_pixel(self, t, y):
        left, top, right, bottom = self._plot_rect()
        px = left + t * (right - left)
        py = top + (self.ymax - y) / (self.ymax - self.ymin) * (bottom - top)
        return px, py

    def _to_data(self, px, py):
        left, top, right, bottom = self._plot_rect()
        t = (px - left) / (right - left)
        y = self.ymax - (py - top) / (bottom - top) * (self.ymax - self.ymin)
        return min(1.0, max(0.0, t)), min(self.ymax, max(self.ymin, y))

    def _on_press(self, event):
        if not self.interactive:
            return
        left, top, right, bottom = self._plot_rect()
        if not (left <= event.x <= right and top <= event.y <= bottom):
            return
        self.drawing = True
        self.points = [self._to_data(event.x, event.y)]
        self.overlay = []
        self.redraw()

    def _on_motion(self, event):
        if not self.interactive or not self.drawing:
            return
        left, top, right, bottom = self._plot_rect()
        px = min(right, max(left, event.x))
        py = min(bottom, max(top, event.y))
        point = self._to_data(px, py)
        if self.points:
            last_t, last_y = self.points[-1]
            if abs(point[0] - last_t) < 1e-5 and abs(point[1] - last_y) < 1e-5:
                return
        self.points.append(point)
        self.redraw()

    def _on_release(self, event):
        if not self.interactive or not self.drawing:
            return
        left, top, right, bottom = self._plot_rect()
        px = min(right, max(left, event.x))
        py = min(bottom, max(top, event.y))
        point = self._to_data(px, py)
        if not self.points or point != self.points[-1]:
            self.points.append(point)
        self.drawing = False
        self.redraw()
        if self.on_draw_end is not None:
            self.on_draw_end(list(self.points))

    def clear(self):
        self.points = []
        self.overlay = []
        self.redraw()

    def set_overlay(self, points):
        self.overlay = list(points)
        self.redraw()

    def set_curve(self, points):
        self.points = list(points)
        self.overlay = []
        if self.auto_scale:
            values = [y for _, y in self.points if math.isfinite(y)]
            largest = max((abs(y) for y in values), default=1.0)
            limit = self._nice_limit(max(1.0, largest * 1.12))
            self.ymin = -limit
            self.ymax = limit
        self.redraw()

    @staticmethod
    def _nice_limit(value):
        exponent = math.floor(math.log10(value))
        base = 10.0 ** exponent
        for multiple in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
            if value <= multiple * base + 1e-12:
                return multiple * base
        return 10.0 * base

    def _y_ticks(self):
        if not self.auto_scale:
            return self.fixed_ticks
        limit = self.ymax
        if limit <= 1.5:
            step = 0.5
        else:
            raw_step = limit / 2.5
            exponent = math.floor(math.log10(raw_step))
            base = 10.0 ** exponent
            step = base
            for multiple in (1.0, 2.0, 2.5, 5.0, 10.0):
                if raw_step <= multiple * base + 1e-12:
                    step = multiple * base
                    break
        count = int(math.floor(limit / step + 1e-9))
        return [i * step for i in range(-count, count + 1)]

    def redraw(self):
        self.delete("all")
        left, top, right, bottom = self._plot_rect()
        width = max(self.winfo_width(), 200)
        height = max(self.winfo_height(), 200)
        self.create_rectangle(left, top, right, bottom, outline="#8b949e", width=1)

        for k in range(9):
            px = left + (right - left) * k / 8.0
            if k % 2 == 0:
                self.create_line(px, top, px, bottom, fill="#d8dee4", width=1)
            else:
                self.create_line(px, top, px, bottom, fill="#eef1f4", width=1)

        for k in range(5):
            px = left + (right - left) * k / 4.0
            label = ("0", "\u03c0/2", "\u03c0", "3\u03c0/2", "2\u03c0")[k]
            self.create_text(px, bottom + 8, text=label, anchor="n", fill="#24292f", font=("Helvetica", 10))

        for tick in self._y_ticks():
            if tick < self.ymin - 1e-9 or tick > self.ymax + 1e-9:
                continue
            _, py = self._to_pixel(0.0, tick)
            colour = "#8b949e" if abs(tick) < 1e-12 else "#eef1f4"
            self.create_line(left, py, right, py, fill=colour, width=1)
            if abs(tick) < 1e-12:
                label = "0"
            else:
                label = ("%g" % tick)
            self.create_text(left - 8, py, text=label, anchor="e", fill="#24292f", font=("Helvetica", 10))

        self.create_text(
            left + (right - left) / 2.0,
            height - 12,
            text="x (radians, one full cycle)",
            anchor="s",
            fill="#57606a",
            font=("Helvetica", 10),
        )

        if self.points:
            coords = []
            ordered = sorted(self.points, key=lambda p: p[0])
            for t, y in ordered:
                px, py = self._to_pixel(t, y)
                py = min(bottom, max(top, py))
                coords.extend((px, py))
            if len(coords) >= 4:
                self.create_line(*coords, fill="#1f6feb", width=3, joinstyle=tk.ROUND, capstyle=tk.ROUND)

        if self.overlay:
            coords = []
            for t, y in self.overlay:
                px, py = self._to_pixel(t, y)
                py = min(bottom, max(top, py))
                coords.extend((px, py))
            if len(coords) >= 4:
                self.create_line(
                    *coords,
                    fill="#d1495b",
                    width=2,
                    dash=(6, 4),
                    joinstyle=tk.ROUND,
                    capstyle=tk.ROUND,
                )


class FourierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Fourier Odd Harmonics")
        self.root.geometry("1160x740")
        self.root.minsize(900, 600)
        self.last_result = None
        self.last_binary_result = None
        self._build_ui()

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.configure("TNotebook.Tab", padding=(16, 8))
        except tk.TclError:
            pass

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.notebook = notebook

        analyse_tab = ttk.Frame(notebook, padding=10)
        reconstruct_tab = ttk.Frame(notebook, padding=10)
        binary_send_tab = ttk.Frame(notebook, padding=10)
        binary_receive_tab = ttk.Frame(notebook, padding=10)
        notebook.add(analyse_tab, text="  Draw \u2192 Odd Harmonics  ")
        notebook.add(reconstruct_tab, text="  Series \u2192 Graph  ")
        notebook.add(binary_send_tab, text="  Graph \u2192 Binary  ")
        notebook.add(binary_receive_tab, text="  Binary \u2192 Graph  ")
        self.binary_send_tab = binary_send_tab
        self.binary_receive_tab = binary_receive_tab

        self._build_analyse_tab(analyse_tab)
        self._build_reconstruct_tab(reconstruct_tab)
        self._build_binary_send_tab(binary_send_tab)
        self._build_binary_receive_tab(binary_receive_tab)

    def _build_analyse_tab(self, parent):
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)
        left = ttk.Frame(parent)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(4, weight=1)

        title = ttk.Label(left, text="Draw one full cycle", font=("Helvetica", 16, "bold"))
        title.grid(row=0, column=0, sticky="w")
        instructions = ttk.Label(
            left,
            text=(
                "Drag across the plot from left (x = 0) to right (x = 2\u03c0) to draw "
                "one complete period. Release to analyse. The blue curve is your drawing; "
                "the red dashed curve is its odd-harmonic Fourier reconstruction."
            ),
            wraplength=350,
            justify="left",
        )
        instructions.grid(row=1, column=0, sticky="ew", pady=(4, 8))

        controls = ttk.Frame(left)
        controls.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        controls.columnconfigure(4, weight=1)
        ttk.Button(controls, text="Clear", command=self._clear_drawing).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(controls, text="Analyse", command=self._analyse_current).grid(row=0, column=1, padx=(0, 10))
        ttk.Label(controls, text="Max odd n:").grid(row=0, column=2, padx=(0, 4))
        self.max_harmonic_var = tk.StringVar(value="99")
        self.max_harmonic_spin = ttk.Spinbox(
            controls,
            from_=1,
            to=MAX_HARMONIC_LIMIT,
            increment=2,
            width=6,
            textvariable=self.max_harmonic_var,
        )
        self.max_harmonic_spin.grid(row=0, column=3)

        self.analyse_status = ttk.Label(left, text="Draw a curve to begin.", wraplength=350, justify="left")
        self.analyse_status.grid(row=3, column=0, sticky="ew", pady=(0, 6))

        text_frame = ttk.Frame(left)
        text_frame.grid(row=4, column=0, sticky="nsew")
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        self.series_output = tk.Text(
            text_frame,
            width=42,
            height=18,
            wrap="none",
            font=("Menlo" if self.root.tk.call("tk", "windowingsystem") == "aqua" else "Consolas", 10),
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=6,
        )
        self.series_output.grid(row=0, column=0, sticky="nsew")
        y_scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.series_output.yview)
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll = ttk.Scrollbar(text_frame, orient="horizontal", command=self.series_output.xview)
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.series_output.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        buttons = ttk.Frame(left)
        buttons.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)
        self.copy_button = ttk.Button(buttons, text="Copy Series", command=self._copy_series)
        self.copy_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.send_button = ttk.Button(buttons, text="Send to Series \u2192 Graph", command=self._send_to_reconstruct)
        self.send_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        right = ttk.Frame(parent)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        self.analyse_canvas = GraphCanvas(right, interactive=True, on_draw_end=self._on_draw_end)
        self.analyse_canvas.grid(row=0, column=0, sticky="nsew")

    def _build_reconstruct_tab(self, parent):
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)
        left = ttk.Frame(parent)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(3, weight=1)

        title = ttk.Label(left, text="Enter an odd-harmonic series", font=("Helvetica", 16, "bold"))
        title.grid(row=0, column=0, sticky="w")
        instructions = ttk.Label(
            left,
            text=(
                "Paste the generated coefficient table, or type an expression in x. "
                "Examples:\n"
                "  4/pi*(sin(x) + sin(3*x)/3 + sin(5*x)/5)\n"
                "  c0 = 0.5\n"
                "  1 0.0 1.2732395447351625\n"
                "  3 0.0 0.4244131815783875"
            ),
            wraplength=350,
            justify="left",
        )
        instructions.grid(row=1, column=0, sticky="ew", pady=(4, 8))

        buttons = ttk.Frame(left)
        buttons.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(buttons, text="Plot Series", command=self._plot_input_series).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(buttons, text="Example", command=self._load_example).grid(row=0, column=1, padx=(0, 6))
        ttk.Button(buttons, text="Clear", command=self._clear_reconstruct).grid(row=0, column=2)

        text_frame = ttk.Frame(left)
        text_frame.grid(row=3, column=0, sticky="nsew")
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        self.series_input = tk.Text(
            text_frame,
            width=42,
            height=20,
            wrap="none",
            font=("Menlo" if self.root.tk.call("tk", "windowingsystem") == "aqua" else "Consolas", 10),
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=6,
            undo=True,
        )
        self.series_input.grid(row=0, column=0, sticky="nsew")
        y_scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.series_input.yview)
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll = ttk.Scrollbar(text_frame, orient="horizontal", command=self.series_input.xview)
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.series_input.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        self.reconstruct_status = ttk.Label(
            left,
            text="Enter a series and press Plot Series.",
            wraplength=350,
            justify="left",
        )
        self.reconstruct_status.grid(row=4, column=0, sticky="ew", pady=(6, 0))

        right = ttk.Frame(parent)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        self.reconstruct_canvas = GraphCanvas(right, interactive=False)
        self.reconstruct_canvas.grid(row=0, column=0, sticky="nsew")

    def _build_binary_send_tab(self, parent):
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)
        left = ttk.Frame(parent)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(4, weight=1)

        title = ttk.Label(left, text="Draw a periodic graph \u2192 binary", font=("Helvetica", 16, "bold"))
        title.grid(row=0, column=0, sticky="w")
        instructions = ttk.Label(
            left,
            text=(
                "Drag across the plot from left (x = 0) to right (x = 2\u03c0) to draw one "
                "full cycle. On release the graph is encoded into a compact binary stream. "
                "Transmit it with the bulb: 1 = ON, 0 = OFF, one steady beat per bit "
                "(about 0.5-0.8 s each), MSB first. The stream starts with calibration "
                "bits 10101010 and ends with an end marker 01010101."
            ),
            wraplength=350,
            justify="left",
        )
        instructions.grid(row=1, column=0, sticky="ew", pady=(4, 8))

        controls = ttk.Frame(left)
        controls.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(controls, text="Clear", command=self._clear_binary_sender).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(controls, text="Encode Binary", command=self._encode_current_binary).grid(row=0, column=1)

        self.binary_send_status = ttk.Label(
            left,
            text="Draw a periodic graph to encode.",
            wraplength=350,
            justify="left",
        )
        self.binary_send_status.grid(row=3, column=0, sticky="ew", pady=(0, 6))

        text_frame = ttk.Frame(left)
        text_frame.grid(row=4, column=0, sticky="nsew")
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        self.binary_output = tk.Text(
            text_frame,
            width=42,
            height=18,
            wrap="char",
            font=("Menlo" if self.root.tk.call("tk", "windowingsystem") == "aqua" else "Consolas", 10),
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=6,
        )
        self.binary_output.grid(row=0, column=0, sticky="nsew")
        y_scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.binary_output.yview)
        y_scroll.grid(row=0, column=1, sticky="ns")
        self.binary_output.configure(yscrollcommand=y_scroll.set)

        buttons = ttk.Frame(left)
        buttons.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)
        self.copy_binary_button = ttk.Button(buttons, text="Copy Binary", command=self._copy_binary)
        self.copy_binary_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.send_binary_button = ttk.Button(
            buttons,
            text="Send to Binary \u2192 Graph",
            command=self._send_binary_to_receiver,
        )
        self.send_binary_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        right = ttk.Frame(parent)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        self.binary_send_canvas = GraphCanvas(right, interactive=True, on_draw_end=self._on_binary_draw_end)
        self.binary_send_canvas.grid(row=0, column=0, sticky="nsew")

    def _build_binary_receive_tab(self, parent):
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=1)
        left = ttk.Frame(parent)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(3, weight=1)

        title = ttk.Label(left, text="Enter the received binary stream", font=("Helvetica", 16, "bold"))
        title.grid(row=0, column=0, sticky="w")
        instructions = ttk.Label(
            left,
            text=(
                "Type the bits as you receive them, MSB first: 1 for bulb ON and 0 for "
                "bulb OFF. Spaces and line breaks are ignored. Press Decode & Plot to "
                "check the checksum and redraw the periodic graph."
            ),
            wraplength=350,
            justify="left",
        )
        instructions.grid(row=1, column=0, sticky="ew", pady=(4, 8))

        buttons = ttk.Frame(left)
        buttons.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(buttons, text="Decode & Plot", command=self._decode_binary_input).grid(
            row=0, column=0, padx=(0, 6)
        )
        ttk.Button(buttons, text="Clear", command=self._clear_binary_receiver).grid(row=0, column=1)

        text_frame = ttk.Frame(left)
        text_frame.grid(row=3, column=0, sticky="nsew")
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        self.binary_input = tk.Text(
            text_frame,
            width=42,
            height=20,
            wrap="char",
            font=("Menlo" if self.root.tk.call("tk", "windowingsystem") == "aqua" else "Consolas", 10),
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=6,
            undo=True,
        )
        self.binary_input.grid(row=0, column=0, sticky="nsew")
        y_scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.binary_input.yview)
        y_scroll.grid(row=0, column=1, sticky="ns")
        self.binary_input.configure(yscrollcommand=y_scroll.set)

        self.binary_receive_status = ttk.Label(
            left,
            text="Enter bits and press Decode & Plot.",
            wraplength=350,
            justify="left",
        )
        self.binary_receive_status.grid(row=4, column=0, sticky="ew", pady=(6, 0))

        right = ttk.Frame(parent)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        self.binary_receive_canvas = GraphCanvas(right, interactive=False)
        self.binary_receive_canvas.grid(row=0, column=0, sticky="nsew")

    def _set_status(self, label, text, error=False):
        label.configure(text=text, foreground="#b42318" if error else "#24292f")

    def _on_draw_end(self, points):
        self._analyse_points(points)

    def _clear_drawing(self):
        self.analyse_canvas.clear()
        self.last_result = None
        self.series_output.delete("1.0", tk.END)
        self._set_status(self.analyse_status, "Cleared. Draw a new curve.")

    def _analyse_current(self):
        self._analyse_points(list(self.analyse_canvas.points))

    def _parse_max_harmonic(self):
        raw = self.max_harmonic_var.get().strip()
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError("Max odd n must be an integer.") from exc
        if value < 1 or value > MAX_HARMONIC_LIMIT:
            raise ValueError("Max odd n must be between 1 and %d." % MAX_HARMONIC_LIMIT)
        return value

    def _analyse_points(self, points):
        if len(points) < 2:
            self._set_status(self.analyse_status, "Draw a longer curve before analysing.", error=True)
            return
        unique_t = sorted({round(t, 9) for t, _ in points})
        if len(unique_t) < 2 or unique_t[-1] - unique_t[0] < 1e-4:
            self._set_status(self.analyse_status, "The curve needs width along the x-axis.", error=True)
            return
        try:
            max_harmonic = self._parse_max_harmonic()
            c0, coeffs = fourier_coefficients(points, max_harmonic)
        except ValueError as exc:
            self._set_status(self.analyse_status, str(exc), error=True)
            return

        self.last_result = (c0, coeffs)
        output = format_series(c0, coeffs)
        self.series_output.delete("1.0", tk.END)
        self.series_output.insert("1.0", output)

        rebuilt = sample_coefficient_series(c0, coeffs)
        self.analyse_canvas.set_overlay(rebuilt)
        rmse = compute_rmse(points, c0, coeffs, count=2001)
        highest = coeffs[-1][0] if coeffs else 0
        terms = len(coeffs)
        self._set_status(
            self.analyse_status,
            "Analysed %d odd harmonics (n = 1 to %d). DC c0 = %.12g. Reconstruction RMSE = %.6g."
            % (terms, highest, c0, rmse),
        )

    def _copy_series(self):
        content = self.series_output.get("1.0", tk.END).strip()
        if not content:
            self._set_status(self.analyse_status, "Nothing to copy yet. Draw and analyse first.", error=True)
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(content + "\n")
        self._set_status(self.analyse_status, "Series copied to clipboard.")

    def _send_to_reconstruct(self):
        if self.last_result is None:
            self._set_status(self.analyse_status, "Draw and analyse a curve first.", error=True)
            return
        content = self.series_output.get("1.0", tk.END).strip() + "\n"
        self.series_input.delete("1.0", tk.END)
        self.series_input.insert("1.0", content)
        self.notebook.select(1)
        self._plot_input_series()

    def _load_example(self):
        example = (
            "# Square wave: odd sine harmonics 4/(pi*n) for odd n\n"
            "4/pi*(sin(x) + sin(3*x)/3 + sin(5*x)/5 + sin(7*x)/7 + "
            "sin(9*x)/9 + sin(11*x)/11 + sin(13*x)/13 + sin(15*x)/15 + "
            "sin(17*x)/17 + sin(19*x)/19)\n"
        )
        self.series_input.delete("1.0", tk.END)
        self.series_input.insert("1.0", example)
        self._plot_input_series()

    def _clear_reconstruct(self):
        self.series_input.delete("1.0", tk.END)
        self.reconstruct_canvas.clear()
        self._set_status(self.reconstruct_status, "Cleared. Enter a series and press Plot Series.")

    def _plot_input_series(self):
        text = self.series_input.get("1.0", tk.END)
        try:
            c0, coeffs = parse_series(text)
            if isinstance(coeffs, _ExpressionSeries):
                points = sample_expression_series(coeffs.tree)
                self.reconstruct_canvas.set_curve(points)
                values = [y for _, y in points]
                self._set_status(
                    self.reconstruct_status,
                    "Plotted expression. Range: %.6g to %.6g over one cycle."
                    % (min(values), max(values)),
                )
            else:
                if coeffs:
                    max_n = max(n for n, _, _ in coeffs)
                    count = max(2001, min(16001, 4 * max_n + 1))
                else:
                    count = 2001
                points = sample_coefficient_series(c0, coeffs, count=count)
                self.reconstruct_canvas.set_curve(points)
                values = [y for _, y in points]
                highest = coeffs[-1][0] if coeffs else 0
                self._set_status(
                    self.reconstruct_status,
                    "Plotted %d odd harmonics (n = 1 to %d). DC c0 = %.12g. Range: %.6g to %.6g."
                    % (len(coeffs), highest, c0, min(values), max(values)),
                )
        except ValueError as exc:
            self._set_status(self.reconstruct_status, str(exc), error=True)


    def _on_binary_draw_end(self, points):
        self._encode_binary_points(points)

    def _encode_current_binary(self):
        self._encode_binary_points(list(self.binary_send_canvas.points))

    def _encode_binary_points(self, points):
        if len(points) < 2:
            self._set_status(self.binary_send_status, "Draw a periodic graph first.", error=True)
            return
        try:
            result = encode_periodic_graph(points)
        except ValueError as exc:
            self._set_status(self.binary_send_status, str(exc), error=True)
            return
        self.last_binary_result = result
        self.binary_output.delete("1.0", tk.END)
        self.binary_output.insert("1.0", result["grouped_bits"] + "\n")
        low_seconds = int(round(result["bit_count"] * 0.5))
        high_seconds = int(round(result["bit_count"] * 0.8))
        self._set_status(
            self.binary_send_status,
            "Encoded %s (N = %d): %d bits (%d bytes). Quantized RMSE = %.6g. "
            "At 0.5-0.8 s per bit that is about %d-%d s."
            % (
                result["mode_label"],
                result["n"],
                result["bit_count"],
                result["byte_count"],
                result["rmse"],
                low_seconds,
                high_seconds,
            ),
        )

    def _clear_binary_sender(self):
        self.binary_send_canvas.clear()
        self.last_binary_result = None
        self.binary_output.delete("1.0", tk.END)
        self._set_status(self.binary_send_status, "Cleared. Draw a new periodic graph.")

    def _copy_binary(self):
        content = self.binary_output.get("1.0", tk.END).strip()
        if not content:
            self._set_status(self.binary_send_status, "Nothing to copy yet. Draw and encode first.", error=True)
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(content + "\n")
        self._set_status(self.binary_send_status, "Binary stream copied to clipboard.")

    def _send_binary_to_receiver(self):
        content = self.binary_output.get("1.0", tk.END).strip()
        if not content:
            self._set_status(self.binary_send_status, "Draw and encode a graph first.", error=True)
            return
        self.notebook.select(self.binary_receive_tab)
        self.binary_input.delete("1.0", tk.END)
        self.binary_input.insert("1.0", content + "\n")
        self._decode_binary_input()

    def _clear_binary_receiver(self):
        self.binary_input.delete("1.0", tk.END)
        self.binary_receive_canvas.clear()
        self._set_status(self.binary_receive_status, "Cleared. Enter bits and press Decode & Plot.")

    def _decode_binary_input(self):
        text = self.binary_input.get("1.0", tk.END)
        try:
            result = decode_bitstream(text)
            max_n = max((n for n, _a, _b in result["coeffs"]), default=1)
            count = max(2001, min(16001, 4 * max_n + 1))
            points = sample_coefficient_series(result["c0"], result["coeffs"], count=count)
            self.binary_receive_canvas.set_curve(points)
            values = [y for _t, y in points]
            self._set_status(
                self.binary_receive_status,
                "Decoded OK (checksum valid): %s, N = %d, %d bits (%d bytes), scale = %.6g. "
                "Range: %.6g to %.6g."
                % (
                    result["mode_label"],
                    result["n"],
                    result["bit_count"],
                    result["byte_count"],
                    result["scale"],
                    min(values),
                    max(values),
                ),
            )
        except ValueError as exc:
            self._set_status(self.binary_receive_status, str(exc), error=True)


def main():
    root = tk.Tk()
    FourierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

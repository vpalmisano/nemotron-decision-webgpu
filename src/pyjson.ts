/**
 * `json.dumps(value, ensure_ascii=False, allow_nan=False)` from Python, byte for byte.
 *
 * The model was trained on prompts serialized by Python, so the separators (`", "`,
 * `": "`), string escapes, and float formatting must match. Two differences are
 * unavoidable in JavaScript and documented in the README:
 *
 * - Integral numbers up to 2^53 print as integers (`2`), because JS has no separate
 *   float type (Python prints a float `2.0`). Larger magnitudes print as Python floats
 *   (`1e+22`), since JS cannot hold such integers exactly anyway.
 * - Objects keep JS property order, which puts integer-like keys (`"1"`, `"42"`) first.
 */

const ESCAPES: Record<string, string> = {
  '"': '\\"',
  "\\": "\\\\",
  "\n": "\\n",
  "\r": "\\r",
  "\t": "\\t",
  "\b": "\\b",
  "\f": "\\f",
};

// Python's ESCAPE regex: control characters, backslash, and double quote.
const ESCAPE_RE = /[\x00-\x1f\\"]/g;

export function pyString(value: string): string {
  return (
    '"' +
    value.replace(ESCAPE_RE, (ch) => ESCAPES[ch] ?? "\\u" + ch.charCodeAt(0).toString(16).padStart(4, "0")) +
    '"'
  );
}

/** Python `repr(float)`: shortest round-trip digits, scientific below 1e-4 and from 1e16. */
export function pyFloat(value: number): string {
  if (!Number.isFinite(value)) {
    throw new TypeError(`Out of range float values are not JSON compliant: ${value}`);
  }
  if (Object.is(value, -0)) return "-0.0";
  const [mantissa, exponentText] = value.toExponential().split("e");
  const exponent = Number(exponentText);
  const negative = mantissa.startsWith("-");
  const digits = mantissa.replace("-", "").replace(".", "");
  let text: string;
  if (exponent >= -4 && exponent < 16) {
    if (exponent >= 0) {
      const whole = digits.slice(0, exponent + 1).padEnd(exponent + 1, "0");
      const fraction = digits.slice(exponent + 1) || "0";
      text = `${whole}.${fraction}`;
    } else {
      text = `0.${"0".repeat(-exponent - 1)}${digits}`;
    }
  } else {
    const fraction = digits.length > 1 ? `.${digits.slice(1)}` : "";
    const sign = exponent < 0 ? "-" : "+";
    text = `${digits[0]}${fraction}e${sign}${String(Math.abs(exponent)).padStart(2, "0")}`;
  }
  return negative ? `-${text}` : text;
}

function pyNumber(value: number): string {
  if (Number.isSafeInteger(value) && !Object.is(value, -0)) return String(value);
  return pyFloat(value);
}

export function pyJsonDumps(value: unknown): string {
  if (value === null) return "null";
  switch (typeof value) {
    case "string":
      return pyString(value);
    case "number":
      return pyNumber(value);
    case "boolean":
      return value ? "true" : "false";
    case "bigint":
      return value.toString();
    case "object": {
      if (Array.isArray(value)) {
        return "[" + value.map((item) => (item === undefined ? "null" : pyJsonDumps(item))).join(", ") + "]";
      }
      const entries = Object.entries(value as Record<string, unknown>).filter(([, v]) => v !== undefined);
      return "{" + entries.map(([k, v]) => `${pyString(k)}: ${pyJsonDumps(v)}`).join(", ") + "}";
    }
    default:
      throw new TypeError(`Object of type ${typeof value} is not JSON serializable`);
  }
}

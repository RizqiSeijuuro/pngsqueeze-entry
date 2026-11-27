// pngsqueeze-entry's main.ts (node22, plain JS syntax, standard library only).
//
// Beats make.fun's "fixed-paeth" house baseline (RGBA always, Paeth always, no palette) with three standard,
// well-known lossless PNG tricks:
//   1. Palette reduction: when an image has <= 256 distinct RGBA colours, write colour type 3 (PLTE + tRNS if any
//      colour isn't fully opaque) with 1-byte-per-pixel indices instead of 4-byte-per-pixel RGBA.
//   2. Colour-type reduction: when not paletted, drop the alpha channel (colour type 2, RGB) if every pixel is
//      fully opaque, and drop colour entirely (colour type 0, grey) if every pixel is additionally R=G=B.
//   3. Adaptive per-row filtering: try all 5 PNG filter types per scanline and keep whichever minimises the
//      "signed absolute sum" heuristic, instead of a single fixed filter for the whole image.
//
// Every input PNG is guaranteed (by the competition's rules) to be 1280x720, colour type 6 (RGBA), 8-bit,
// non-interlaced, stored (zlib stored blocks) with every row filtered type 0 (None) -- so the decoder below for
// *inputs* only needs to handle that one simple shape. The encoder (and its paired self-check decoder, which
// handles every colour type/filter we might produce) is a general small PNG codec written from the spec.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync, constants as zlibConstants } from 'node:zlib';

const PNG_SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

// ---------------------------------------------------------------------------------------------------------------
// CRC-32 (ISO 3309 / IEEE 802.3), the standard table-based algorithm PNG chunks use for their trailing checksum.
// ---------------------------------------------------------------------------------------------------------------

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) !== 0 ? (0xedb88320 ^ (c >>> 1)) : c >>> 1;
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Minimal PNG chunk writer: signature + chunks, each framed as big-endian length, 4-byte ASCII type, data, CRC-32.
// ---------------------------------------------------------------------------------------------------------------

function makeChunk(type, data) {
  const typeBytes = Uint8Array.from(type, (ch) => ch.charCodeAt(0));
  const body = new Uint8Array(4 + data.length);
  body.set(typeBytes, 0);
  body.set(data, 4);
  const out = new Uint8Array(4 + body.length + 4);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  out.set(body, 4);
  view.setUint32(4 + body.length, crc32(body));
  return out;
}

function pngOf(chunks) {
  let size = PNG_SIGNATURE.length;
  for (const c of chunks) size += c.length;
  const out = new Uint8Array(size);
  out.set(PNG_SIGNATURE, 0);
  let at = PNG_SIGNATURE.length;
  for (const c of chunks) {
    out.set(c, at);
    at += c.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8; // bit depth: always 8 here
  d[9] = colourType;
  d[10] = 0; // compression method
  d[11] = 0; // filter method
  d[12] = 0; // no interlace
  return d;
}

// ---------------------------------------------------------------------------------------------------------------
// Decoding an INPUT image: per the competition's rules every image.png under $MAKEFUN_INPUT_DIR is guaranteed to
// be 1280x720, colour type 6 (RGBA), 8-bit, non-interlaced, stored, with every row's filter byte 0 (None). So we
// only need to: find IHDR for width/height, concatenate IDAT data, inflate it, and strip the leading filter byte
// (always 0) off every row to get width*4 RGBA bytes per row.
// ---------------------------------------------------------------------------------------------------------------

function decodeInputPng(bytes) {
  for (let i = 0; i < PNG_SIGNATURE.length; i++) {
    if (bytes[i] !== PNG_SIGNATURE[i]) throw new Error('not a PNG (bad signature)');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = PNG_SIGNATURE.length;
  let width = 0;
  let height = 0;
  let sawIhdr = false;
  const idatParts = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      const depth = data[8];
      const colourType = data[9];
      const interlace = data[12];
      if (depth !== 8) throw new Error(`input IHDR bit depth ${depth}, expected 8`);
      if (colourType !== 6) throw new Error(`input IHDR colour type ${colourType}, expected 6`);
      if (interlace !== 0) throw new Error('input IHDR is interlaced, expected not');
      sawIhdr = true;
    } else if (type === 'IDAT') {
      idatParts.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  if (!sawIhdr) throw new Error('input PNG has no IHDR');
  if (width !== 1280 || height !== 720) throw new Error(`input is ${width}x${height}, expected 1280x720`);
  const inflated = inflateSync(idatParts.length === 1 ? idatParts[0] : Buffer.concat(idatParts));
  const stride = width * 4;
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const rowStart = y * (stride + 1);
    const filterType = inflated[rowStart];
    if (filterType !== 0) throw new Error(`input row ${y} has filter type ${filterType}, expected 0`);
    rgba.set(inflated.subarray(rowStart + 1, rowStart + 1 + stride), y * stride);
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------------------------------------------------------
// Encoding: palette / colour-type reduction, then adaptive per-row filtering, then deflate.
// ---------------------------------------------------------------------------------------------------------------

const PALETTE_LIMIT = 256;

/**
 * Distinct RGBA colours, or null if there are more than `limit`. Palette order matters a lot for compression: a
 * naive first-occurrence order scrambles any spatial correlation (a smooth grey ramp or dithered gradient turns
 * into near-random index bytes that no filter can predict). So we sort the distinct colours into a canonical
 * perceptual-luminance order (ties broken lexicographically on r, g, b, a so the order is fully deterministic) --
 * visually/numerically similar colours land on nearby index values, which keeps gradients predictable for the
 * per-row filters. This costs nothing on "flat colour" images (large uniform blocks compress the same whatever
 * the index order) and is a large win on gradient/dithered palette images.
 */
function scanPalette(rgba, width, height, limit) {
  const n = width * height;
  const seen = new Map(); // packed colour key -> [r, g, b, a], dedup only, insertion order irrelevant
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const r = rgba[o];
    const g = rgba[o + 1];
    const b = rgba[o + 2];
    const a = rgba[o + 3];
    const key = ((r * 256 + g) * 256 + b) * 256 + a;
    if (!seen.has(key)) {
      if (seen.size >= limit) return null;
      seen.set(key, [r, g, b, a]);
    }
  }
  const palette = Array.from(seen.values());
  palette.sort((x, y) => {
    const lumX = 299 * x[0] + 587 * x[1] + 114 * x[2];
    const lumY = 299 * y[0] + 587 * y[1] + 114 * y[2];
    if (lumX !== lumY) return lumX - lumY;
    if (x[0] !== y[0]) return x[0] - y[0];
    if (x[1] !== y[1]) return x[1] - y[1];
    if (x[2] !== y[2]) return x[2] - y[2];
    return x[3] - y[3];
  });
  const map = new Map();
  for (let idx = 0; idx < palette.length; idx++) {
    const [r, g, b, a] = palette[idx];
    map.set(((r * 256 + g) * 256 + b) * 256 + a, idx);
  }
  return { map, palette };
}

function buildPaletteIndices(rgba, width, height, map) {
  const n = width * height;
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const key = ((rgba[o] * 256 + rgba[o + 1]) * 256 + rgba[o + 2]) * 256 + rgba[o + 3];
    indices[i] = map.get(key);
  }
  return indices;
}

/** 6 (RGBA) if any pixel is transparent, else 2 (RGB) if any pixel isn't grey, else 0 (grey). */
function pickColourType(rgba, n) {
  for (let i = 0; i < n; i++) {
    if (rgba[i * 4 + 3] !== 255) return 6;
  }
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    if (rgba[o] !== rgba[o + 1] || rgba[o + 1] !== rgba[o + 2]) return 2;
  }
  return 0;
}

function samplesForColourType(rgba, width, height, colourType) {
  const n = width * height;
  if (colourType === 6) return { samples: rgba, bpp: 4 };
  if (colourType === 2) {
    const out = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) {
      const o = i * 4;
      const d = i * 3;
      out[d] = rgba[o];
      out[d + 1] = rgba[o + 1];
      out[d + 2] = rgba[o + 2];
    }
    return { samples: out, bpp: 3 };
  }
  // colourType === 0: grey
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = rgba[i * 4];
  return { samples: out, bpp: 1 };
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

/** Filter one row (type 0..4) of `cur` (prev row or null) into `out`, Uint8Array wrap-around giving mod-256 math. */
function filterRowInto(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paethPredictor(a, b, c);
    }
  }
}

/** The "minimum sum of absolute differences" heuristic: filtered bytes read as signed (-128..127), summed abs. */
function signedAbsSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

/** Adaptive per-row filtering: for every scanline, independently pick whichever of the 5 filter types minimises
 *  signedAbsSum (lowest filter type wins a tie). Returns the filter-byte-prefixed raw stream ready to deflate. */
function adaptiveFilterImage(samples, width, height, bpp) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = [new Uint8Array(stride), new Uint8Array(stride), new Uint8Array(stride), new Uint8Array(stride), new Uint8Array(stride)];
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    let bestType = 0;
    let bestSum = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRowInto(t, cur, prev, bpp, trial[t]);
      const s = signedAbsSum(trial[t]);
      if (s < bestSum) {
        bestSum = s;
        bestType = t;
      }
    }
    raw[y * (stride + 1)] = bestType;
    raw.set(trial[bestType], y * (stride + 1) + 1);
  }
  return raw;
}

/** Deflate at level 9 with both the default strategy and Z_FILTERED, keeping whichever is smaller. */
function bestDeflate(raw) {
  const plain = deflateSync(raw, { level: 9 });
  const filtered = deflateSync(raw, { level: 9, strategy: zlibConstants.Z_FILTERED });
  return plain.length <= filtered.length ? plain : filtered;
}

/** Every row filtered with the single fixed `type` (0..4) -- used as a candidate to compare against the adaptive
 *  per-row choice, since the minsum heuristic is only a proxy for deflate size and is occasionally beaten by a
 *  single fixed filter on photo-like content. */
function fixedFilterImage(samples, width, height, bpp, type) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    raw[y * (stride + 1)] = type;
    filterRowInto(type, cur, prev, bpp, raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)));
  }
  return raw;
}

/** The smallest deflate output among: adaptive per-row minsum filtering, and every row fixed to Paeth (filter 4,
 *  the house baseline's choice) -- each tried at deflate level 9 with both the default and Z_FILTERED strategies. */
function bestFilteredDeflate(samples, width, height, bpp) {
  const adaptiveRaw = adaptiveFilterImage(samples, width, height, bpp);
  const paethRaw = fixedFilterImage(samples, width, height, bpp, 4);
  const adaptiveOut = bestDeflate(adaptiveRaw);
  const paethOut = bestDeflate(paethRaw);
  return adaptiveOut.length <= paethOut.length ? adaptiveOut : paethOut;
}

function encodePng(rgba, width, height) {
  const n = width * height;
  const scan = scanPalette(rgba, width, height, PALETTE_LIMIT);

  let colourType;
  let samples;
  let bpp;
  let paletteChunkData = null;
  let trnsChunkData = null;

  if (scan !== null) {
    colourType = 3;
    bpp = 1;
    samples = buildPaletteIndices(rgba, width, height, scan.map);
    const palette = scan.palette;
    paletteChunkData = new Uint8Array(palette.length * 3);
    for (let e = 0; e < palette.length; e++) {
      paletteChunkData[e * 3] = palette[e][0];
      paletteChunkData[e * 3 + 1] = palette[e][1];
      paletteChunkData[e * 3 + 2] = palette[e][2];
    }
    let lastNonOpaque = -1;
    for (let e = 0; e < palette.length; e++) if (palette[e][3] !== 255) lastNonOpaque = e;
    if (lastNonOpaque >= 0) {
      trnsChunkData = new Uint8Array(lastNonOpaque + 1);
      for (let e = 0; e <= lastNonOpaque; e++) trnsChunkData[e] = palette[e][3];
    }
  } else {
    colourType = pickColourType(rgba, n);
    const built = samplesForColourType(rgba, width, height, colourType);
    samples = built.samples;
    bpp = built.bpp;
  }

  const idatData = bestFilteredDeflate(samples, width, height, bpp);

  const chunks = [makeChunk('IHDR', ihdrOf(width, height, colourType))];
  if (paletteChunkData !== null) chunks.push(makeChunk('PLTE', paletteChunkData));
  if (trnsChunkData !== null) chunks.push(makeChunk('tRNS', trnsChunkData));
  chunks.push(makeChunk('IDAT', idatData));
  chunks.push(makeChunk('IEND', new Uint8Array(0)));
  return pngOf(chunks);
}

// ---------------------------------------------------------------------------------------------------------------
// Self-check decoder: a small general PNG reader (colour types 0, 2, 3, 6; all 5 filter types) used only to
// round-trip our own freshly-written output before we trust it, never used to read competition inputs.
// ---------------------------------------------------------------------------------------------------------------

const CHANNELS_BY_COLOUR_TYPE = { 0: 1, 2: 3, 3: 1, 6: 4 };

function unfilterSamples(raw, width, height, bpp) {
  const stride = width * bpp;
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const filterType = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (filterType === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (filterType === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (filterType === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (filterType === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else if (filterType === 4) {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paethPredictor(a, b, c);
      }
    } else {
      throw new Error(`self-check: row ${y} has unknown filter type ${filterType}`);
    }
  }
  return samples;
}

function decodeOwnPng(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = PNG_SIGNATURE.length;
  let width = 0;
  let height = 0;
  let colourType = -1;
  let palette = null;
  let trns = null;
  const idatParts = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      colourType = data[9];
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idatParts.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  const bpp = CHANNELS_BY_COLOUR_TYPE[colourType];
  const stride = width * bpp;
  const inflated = inflateSync(idatParts.length === 1 ? idatParts[0] : Buffer.concat(idatParts));
  const samples = unfilterSamples(inflated, width, height, bpp);
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = 255;
    }
  } else if (colourType === 0) {
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = 255;
    }
  } else if (colourType === 3) {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  } else {
    throw new Error(`self-check: unsupported colour type ${colourType}`);
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------------------------------------------------------
// Main: read every instance, encode, verify losslessness against the original, write.
// ---------------------------------------------------------------------------------------------------------------

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// readdirSync(...).sort() below fixes a deterministic, filesystem-order-independent iteration order; nothing in
// this file reads the wall clock to change its behaviour, so a given input always produces the exact same bytes.
for (const id of readdirSync(INPUT_DIR).sort()) {
  const inputBytes = new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png')));
  const { width, height, rgba } = decodeInputPng(inputBytes);

  const outBytes = encodePng(rgba, width, height);

  // Lossless round-trip self-check before writing: never ship a mismatching pixel.
  const check = decodeOwnPng(outBytes);
  if (check.width !== width || check.height !== height) {
    throw new Error(`${id}: round-trip size mismatch (${check.width}x${check.height} vs ${width}x${height})`);
  }
  for (let i = 0; i < rgba.length; i++) {
    if (check.rgba[i] !== rgba[i]) {
      throw new Error(`${id}: round-trip pixel mismatch at byte offset ${i}`);
    }
  }

  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), outBytes);
}

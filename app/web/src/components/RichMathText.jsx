import { useMemo } from 'react';
import katex from 'katex';

const CLASS_HUMAN = {
  CLASS_CONN: 'connected graphs',
  CLASS_TREE: 'trees',
  CLASS_BIP: 'bipartite graphs',
  CLASS_REG: 'regular graphs',
  CLASS_CUBIC: 'cubic graphs',
  CLASS_TRIFREE: 'triangle-free graphs',
  CLASS_CLAWFREE: 'claw-free graphs',
  CLASS_PLANAR: 'planar graphs'
};

/**
 * Strip accidental duplicate outer math delimiters and normalize Unicode math glyphs
 * into valid KaTeX commands before rendering.
 */
export function renderKatex(tex, displayMode = false) {
  let cleaned = String(tex || '').trim();
  while (cleaned) {
    if (cleaned.startsWith('$$') && cleaned.endsWith('$$') && cleaned.length > 4) {
      cleaned = cleaned.slice(2, -2).trim();
    } else if (cleaned.startsWith('\\[') && cleaned.endsWith('\\]') && cleaned.length > 4) {
      cleaned = cleaned.slice(2, -2).trim();
    } else if (cleaned.startsWith('\\(') && cleaned.endsWith('\\)') && cleaned.length > 4) {
      cleaned = cleaned.slice(2, -2).trim();
    } else if (
      cleaned.startsWith('$') &&
      cleaned.endsWith('$') &&
      cleaned.length > 2 &&
      !cleaned.slice(1, -1).includes('$')
    ) {
      cleaned = cleaned.slice(1, -1).trim();
    } else {
      break;
    }
  }
  if (!cleaned) return '';

  cleaned = cleaned
    .replace(/≤/g, '\\le ')
    .replace(/≥/g, '\\ge ')
    .replace(/≠/g, '\\ne ')
    .replace(/→/g, '\\to ')
    .replace(/±/g, '\\pm ')
    .replace(/≈/g, '\\approx ')
    .replace(/·/g, '\\cdot ')
    .replace(/λ₁/g, '\\lambda_1 ')
    .replace(/λ₂/g, '\\lambda_2 ')
    .replace(/λₙ/g, '\\lambda_n ')
    .replace(/μ₂/g, '\\mu_2 ')
    .replace(/μₙ/g, '\\mu_n ')
    .replace(/d̄/g, '\\bar{d}')
    .replace(/Δ/g, '\\Delta ')
    .replace(/δ/g, '\\delta ')
    .replace(/α/g, '\\alpha ')
    .replace(/ω/g, '\\omega ')
    .replace(/χ/g, '\\chi ')
    .replace(/γ/g, '\\gamma ')
    .replace(/ν/g, '\\nu ')
    .replace(/π/g, '\\pi ')
    .replace(/θ/g, '\\theta ');

  try {
    return katex.renderToString(cleaned, { throwOnError: false, strict: 'ignore', displayMode });
  } catch {
    return cleaned;
  }
}

function formatUnicodeSymbols(text) {
  return text
    .replace(/<=/g, '≤')
    .replace(/>=/g, '≥')
    .replace(/!=/g, '≠')
    .replace(/->/g, '→')
    .replace(/\+-/g, '±')
    .replace(/~=/g, '≈')
    .replace(/(\d)\s*\*\s*([A-Za-zα-ωΑ-Ω])/g, '$1·$2')
    .replace(/\s+\*\s+/g, ' · ')
    .replace(/\bDelta\b/g, 'Δ')
    .replace(/\bdelta\b/g, 'δ')
    .replace(/\balpha\b/g, 'α')
    .replace(/\bomega\b/g, 'ω')
    .replace(/\bchi\b/g, 'χ')
    .replace(/\bgamma\b/g, 'γ')
    .replace(/\bnu\b/g, 'ν')
    .replace(/\btheta\b/g, 'θ')
    .replace(/\bpi\b/g, 'π')
    .replace(/\bRandic\b/g, 'Randić');
}

const PLAIN_MATH_RE = new RegExp(
  [
    String.raw`\\(?:frac|sqrt)\{(?:[^{}]|\{[^{}]*\})*\}(?:\{(?:[^{}]|\{[^{}]*\})*\})?`,
    String.raw`\\(?:lambda|mu|alpha|beta|gamma|omega|chi|nu|Delta|delta|pi|theta|bar|hat|vec|tilde)(?:\{[^{}]+\}|_\{?[A-Za-z0-9,]+\}?)?(?:\^\{?[A-Za-z0-9+-]+\}?)?`,
    String.raw`\\(?:le|leq|ge|geq|ne|neq|approx|pm|cdot|times|to|infty|int|sum|prod)\b`,
    String.raw`sqrt\(([^()\n]+)\)`,
    String.raw`\b([KCPQWS])_\{([0-9,]+)\}`,
    String.raw`\b([KCPQWS])_(\d+)\b`,
    String.raw`\b(?:lambda|lam)_([12n])\b`,
    String.raw`\bmu_([2n])\b`,
    String.raw`\bd_avg\b`,
    String.raw`\bd_max\b`,
    String.raw`\bd_min\b`,
    String.raw`\bM_1(\(G\))?\b`,
    String.raw`\b(alpha|chi|omega|gamma|nu)\(G\)`,
    String.raw`\b([EWRHDrZT])\(G\)`,
    String.raw`([A-Za-z0-9)])\*\*(\([^)\n]+\)|[A-Za-z0-9+-]+)`,
    String.raw`([A-Za-z)])\^(\([^)\n]+\)|\{[^}\n]+\}|[A-Za-z0-9]+)`
  ].join('|'),
  'g'
);

/**
 * Tokenize ONLY non-math plain text segments into plain text (with Unicode math symbols)
 * and inline KaTeX tokens, without ever mutating already-delimited LaTeX.
 */
export function tokenizePlainMath(segment) {
  let out = String(segment || '');
  for (const [tok, label] of Object.entries(CLASS_HUMAN)) {
    out = out.replaceAll(tok, label);
  }

  const tokens = [];
  PLAIN_MATH_RE.lastIndex = 0;
  let last = 0;
  let match;
  while ((match = PLAIN_MATH_RE.exec(out)) !== null) {
    if (match.index > last) {
      tokens.push({ type: 'text', value: formatUnicodeSymbols(out.slice(last, match.index)) });
    }
    const full = match[0];
    let tex = full;
    if (match[1] !== undefined) {
      const inner = match[1].trim().replace(/\s*\*\s*/g, ' \\cdot ');
      tex = `\\sqrt{${inner}}`;
    } else if (match[2] !== undefined && match[3] !== undefined) {
      tex = `${match[2]}_{${match[3]}}`;
    } else if (match[4] !== undefined && match[5] !== undefined) {
      tex = `${match[4]}_{${match[5]}}`;
    } else if (match[6] !== undefined) {
      tex = `\\lambda_${match[6]}`;
    } else if (match[7] !== undefined) {
      tex = `\\mu_${match[7]}`;
    } else if (full === 'd_avg') {
      tex = '\\bar{d}';
    } else if (full === 'd_max') {
      tex = '\\Delta';
    } else if (full === 'd_min') {
      tex = '\\delta';
    } else if (full === 'M_1' || full === 'M_1(G)') {
      tex = match[8] ? 'M_1(G)' : 'M_1';
    } else if (match[9] !== undefined) {
      tex = `\\${match[9]}(G)`;
    } else if (match[10] !== undefined) {
      tex = `${match[10]}(G)`;
    } else if (match[11] !== undefined && match[12] !== undefined) {
      let exp = match[12];
      if (exp.startsWith('(') && exp.endsWith(')')) exp = exp.slice(1, -1);
      tex = `${match[11]}^{${exp}}`;
    } else if (match[13] !== undefined && match[14] !== undefined) {
      let exp = match[14];
      if ((exp.startsWith('(') && exp.endsWith(')')) || (exp.startsWith('{') && exp.endsWith('}'))) {
        exp = exp.slice(1, -1);
      }
      tex = `${match[13]}^{${exp}}`;
    }
    tokens.push({ type: 'math-inline', value: tex });
    last = match.index + full.length;
  }
  if (last < out.length) {
    tokens.push({ type: 'text', value: formatUnicodeSymbols(out.slice(last)) });
  }
  return tokens;
}

const PROTECTED_TOKEN_RE = /(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$[^\s$](?:[^$\n]*?[^\s$])?\$|`[^`\n]+?`|\*\*[^*\n]+?\*\*)/g;

export function tokenizeInlineRichMath(text) {
  const src = String(text || '');
  const parts = [];
  PROTECTED_TOKEN_RE.lastIndex = 0;
  let last = 0;
  let match;
  while ((match = PROTECTED_TOKEN_RE.exec(src)) !== null) {
    if (match.index > last) {
      parts.push(...tokenizePlainMath(src.slice(last, match.index)));
    }
    const raw = match[0];
    if ((raw.startsWith('$$') && raw.endsWith('$$')) || (raw.startsWith('\\[') && raw.endsWith('\\]'))) {
      parts.push({ type: 'math-display', value: raw.slice(2, -2).trim() });
    } else if (raw.startsWith('\\(') && raw.endsWith('\\)')) {
      parts.push({ type: 'math-inline', value: raw.slice(2, -2).trim() });
    } else if (raw.startsWith('$') && raw.endsWith('$')) {
      parts.push({ type: 'math-inline', value: raw.slice(1, -1).trim() });
    } else if (raw.startsWith('`') && raw.endsWith('`')) {
      parts.push({ type: 'code', value: raw.slice(1, -1) });
    } else if (raw.startsWith('**') && raw.endsWith('**')) {
      parts.push({ type: 'bold', value: raw.slice(2, -2) });
    }
    last = match.index + raw.length;
  }
  if (last < src.length) {
    parts.push(...tokenizePlainMath(src.slice(last)));
  }
  return parts;
}

export function splitDisplayBlocks(text) {
  const src = String(text || '');
  const blockRe = /(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\])/g;
  const segments = [];
  let last = 0;
  let match;
  while ((match = blockRe.exec(src)) !== null) {
    if (match.index > last) {
      segments.push({ kind: 'prose', value: src.slice(last, match.index) });
    }
    segments.push({ kind: 'display', value: match[0].slice(2, -2).trim() });
    last = match.index + match[0].length;
  }
  if (last < src.length) {
    segments.push({ kind: 'prose', value: src.slice(last) });
  }

  const blocks = [];
  for (const seg of segments) {
    if (seg.kind === 'display') {
      if (seg.value) blocks.push({ kind: 'display', tex: seg.value });
      continue;
    }
    const rawLines = seg.value.split(/\r?\n/);
    let listItems = [];
    const flushList = () => {
      if (listItems.length > 0) {
        blocks.push({ kind: 'list', items: listItems });
        listItems = [];
      }
    };
    for (const line of rawLines) {
      const trimmed = line.trim();
      if (!trimmed) {
        flushList();
        continue;
      }
      if (/^(?:•|-|\*)\s+/.test(trimmed)) {
        listItems.push(trimmed.replace(/^(?:•|-|\*)\s+/, ''));
      } else {
        flushList();
        blocks.push({ kind: 'para', text: trimmed });
      }
    }
    flushList();
  }
  return blocks;
}

function InlineTokens({ text }) {
  const tokens = useMemo(() => tokenizeInlineRichMath(text), [text]);

  return tokens.map((tok, i) => {
    if (tok.type === 'math-display') {
      return (
        <div
          key={i}
          className="rich-math__display"
          dangerouslySetInnerHTML={{ __html: renderKatex(tok.value, true) }}
        />
      );
    }
    if (tok.type === 'math-inline') {
      return (
        <span
          key={i}
          className="rich-math__inline"
          dangerouslySetInnerHTML={{ __html: renderKatex(tok.value, false) }}
        />
      );
    }
    if (tok.type === 'code') {
      return <code key={i} className="rich-math__code">{tok.value}</code>;
    }
    if (tok.type === 'bold') {
      return <strong key={i}><InlineTokens text={tok.value} /></strong>;
    }
    return <span key={i}>{tok.value}</span>;
  });
}

export default function RichMathText({ text, className = '' }) {
  const blocks = useMemo(() => splitDisplayBlocks(text), [text]);

  if (!text) return null;

  return (
    <div className={`rich-math ${className}`}>
      {blocks.map((blk, idx) =>
        blk.kind === 'display' ? (
          <div
            key={idx}
            className="rich-math__display"
            dangerouslySetInnerHTML={{ __html: renderKatex(blk.tex, true) }}
          />
        ) : blk.kind === 'list' ? (
          <ul key={idx} className="rich-math__list">
            {blk.items.map((item, j) => (
              <li key={j}>
                <InlineTokens text={item} />
              </li>
            ))}
          </ul>
        ) : (
          <p key={idx} className="rich-math__para">
            <InlineTokens text={blk.text} />
          </p>
        )
      )}
    </div>
  );
}

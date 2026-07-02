const ESCAPE = /[&<>"']/g;
const CHARS = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
function esc(s) { return s.replace(ESCAPE, (c) => CHARS[c]); }

function parseInline(text) {
  text = esc(text);
  // bold: **text**
  text = text.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  // italic: *text*
  text = text.replace(/\*(.+?)\*/g, '<em>$1</em>');
  // inline code: `text`
  text = text.replace(/`(.+?)`/g, '<code>$1</code>');
  return text;
}

export function renderMarkdown(text) {
  if (!text) return '';

  const lines = text.split('\n');
  const out = [];
  let inList = false;
  let listType = null; // 'ul' | 'ol'

  function closeList() {
    if (inList) {
      out.push(listType === 'ol' ? '</ol>' : '</ul>');
      inList = false;
      listType = null;
    }
  }

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    const trimmed = raw.trim();

    // Empty line → close list, add break
    if (!trimmed) {
      closeList();
      continue;
    }

    // Unordered list: - item or * item
    const ulMatch = trimmed.match(/^[-*]\s+(.+)/);
    if (ulMatch) {
      if (!inList || listType !== 'ul') {
        closeList();
        out.push('<ul>');
        inList = true;
        listType = 'ul';
      }
      out.push(`<li>${parseInline(ulMatch[1])}</li>`);
      continue;
    }

    // Ordered list: 1. item
    const olMatch = trimmed.match(/^\d+[.)]\s+(.+)/);
    if (olMatch) {
      if (!inList || listType !== 'ol') {
        closeList();
        out.push('<ol>');
        inList = true;
        listType = 'ol';
      }
      out.push(`<li>${parseInline(olMatch[1])}</li>`);
      continue;
    }

    // Not a list item → close any open list
    closeList();

    // Heading: ## text or ### text
    const hMatch = trimmed.match(/^(#{1,3})\s+(.+)/);
    if (hMatch) {
      const level = hMatch[1].length;
      out.push(`<h${level}>${parseInline(hMatch[2])}</h${level}>`);
      continue;
    }

    // Horizontal rule
    if (/^[-*_]{3,}$/.test(trimmed)) {
      out.push('<hr/>');
      continue;
    }

    // Regular paragraph
    out.push(`<p>${parseInline(trimmed)}</p>`);
  }

  closeList();
  return out.join('');
}

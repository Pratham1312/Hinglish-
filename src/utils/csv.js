import { parse } from 'csv-parse/sync';

/**
 * Parses a CSV string with headers into an array of row objects, normalizing
 * header names to lowercase trimmed keys.
 */
export function parseCsvRecords(csvContent) {
  const records = parse(csvContent, {
    columns: (headers) => headers.map((h) => String(h).trim().toLowerCase()),
    skip_empty_lines: true,
    relax_column_count: true,
    bom: true,
    trim: false,
  });
  return records;
}

/**
 * Escapes a single CSV field according to RFC 4180.
 */
export function escapeCsvCell(value) {
  const str = value === null || value === undefined ? '' : String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Serializes headers and 2D row arrays into an RFC 4180 CSV string.
 */
export function stringifyCsv(headers, rows) {
  const lines = [headers.map(escapeCsvCell).join(',')];
  for (const row of rows) {
    lines.push(row.map(escapeCsvCell).join(','));
  }
  return `${lines.join('\n')}\n`;
}

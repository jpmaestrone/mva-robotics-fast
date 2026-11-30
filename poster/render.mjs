// Print the local HTML with Chromium and rasterize the actual PDF with Poppler.
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { mkdir, mkdtemp, readFile, rename, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const stylesheet = await readFile(new URL('poster.css', import.meta.url), 'utf8');
const [, width, height] = stylesheet.match(/@page\s*\{\s*size:\s*([\d.]+)mm\s+([\d.]+)mm/) ?? [];
if (!width || !height) throw new Error('Set an explicit width and height in mm in @page.');

const output = fileURLToPath(new URL('../outputs/poster/', import.meta.url));
await mkdir(output, { recursive: true });
const scratch = await mkdtemp(join(output, '.render-'));
try {
  const pdf = join(scratch, 'poster.pdf');
  await printPoster(pdf);
  checkPdf(pdf);
  execFileSync(process.env.POSTER_PDFTOPPM || 'pdftoppm', [
    '-png', '-scale-to', '2400', '-singlefile', pdf, join(scratch, 'poster-preview'),
  ], { stdio: 'inherit' });
  for (const filename of ['poster.pdf', 'poster-preview.png']) {
    await rename(join(scratch, filename), join(output, filename));
  }
  console.log('PDF and PNG exported to', output);
} finally {
  await rm(scratch, { recursive: true, force: true });
}

/** Print at actual size once local images and fonts are ready. */
async function printPoster(pdf) {
  const browser = await chromium.launch({ executablePath: process.env.POSTER_CHROMIUM || undefined });
  try {
    const page = await browser.newPage({
      viewport: {
        width: Math.ceil(Number(width) * 96 / 25.4),
        height: Math.ceil(Number(height) * 96 / 25.4),
      },
    });
    await page.emulateMedia({ media: 'print' });
    await page.goto(new URL('index.html', import.meta.url).href);
    const layout = await page.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].map(image => image.decode()));
      const poster = document.querySelector('.poster');
      const bounds = poster.getBoundingClientRect();
      const overflows = [...poster.querySelectorAll('h1, h2, h3, p, figure, figcaption, table')]
        .filter(block => block.scrollWidth > block.clientWidth + 2)
        .map(block => block.textContent.trim() || block.className);
      return { widthMm: bounds.width * 25.4 / 96, heightMm: bounds.height * 25.4 / 96, overflows };
    });
    if (Math.abs(layout.widthMm - Number(width)) > 0.1) {
      throw new Error('Set --paper to the same width as @page.');
    }
    if (layout.overflows.length || layout.heightMm > Number(height)) {
      throw new Error(`Layout uses ${layout.heightMm.toFixed(1)} mm of ${height} mm. Overflows: ${layout.overflows.join(', ')}`);
    }
    console.log(`HTML layout uses ${layout.heightMm.toFixed(1)} mm of ${height} mm.`);
    await page.pdf({
      path: pdf, preferCSSPageSize: true, scale: 1, printBackground: true,
      displayHeaderFooter: false, tagged: true,
    });
  } finally {
    await browser.close();
  }
}

/** Require one portrait page within Chromium's paper-size rounding tolerance. */
function checkPdf(pdf) {
  const info = execFileSync(process.env.POSTER_PDFINFO || 'pdfinfo', [pdf], { encoding: 'utf8' });
  const pages = info.match(/^Pages:\s+(\d+)/m)?.[1];
  const dimensions = info.match(/^Page size:\s+([\d.]+) x ([\d.]+) pts/m)?.slice(1);
  const actual = dimensions?.map(points => Number(points) * 25.4 / 72);
  if (pages !== '1' || !actual || actual.some((mm, index) => Math.abs(mm - [width, height][index]) > 0.5)) {
    throw new Error(`Expected one ${width} × ${height} mm page.\n${info}`);
  }
  console.log(`PDF: ${pages} page, ${actual.map(mm => mm.toFixed(2)).join(' × ')} mm.`);
}

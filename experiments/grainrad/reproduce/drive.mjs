// Grainrad headless driver — reproduces the samples in ../samples/
// Requires: node >= 18, npm i puppeteer-core, and Google Chrome / Chromium.
// The shared preview browser used during the experiment had no GPU adapter
// ("WebGPU not available / No compatible renderer available"), so this drives
// a local headless Chrome with software WebGL2 (SwiftShader) instead.
//
// Usage:
//   npm i puppeteer-core
//   node drive.mjs <image.jpg> <outDir> [outputWidth] [charset]
// Example:
//   node drive.mjs ../samples/face-crop.jpg /tmp/out 240 STANDARD
import puppeteer from 'puppeteer-core';
import fs from 'fs';
import path from 'path';

const [, , imagePath, outDir, ow = '160', charset = 'STANDARD'] = process.argv;
if (!imagePath || !outDir) {
  console.error('usage: node drive.mjs <image.jpg> <outDir> [outputWidth] [charset]');
  process.exit(1);
}
fs.mkdirSync(outDir, { recursive: true });
const DOWNLOADS = path.join(outDir, 'dl');
fs.mkdirSync(DOWNLOADS, { recursive: true });
const sleep = ms => new Promise(r => setTimeout(r, ms));

const browser = await puppeteer.launch({
  executablePath: '/usr/bin/google-chrome', // adjust to your Chrome/Chromium
  args: ['--headless=new',
    '--enable-unsafe-swiftshader', '--use-gl=angle', '--use-angle=swiftshader'],
  headless: true, defaultViewport: { width: 1600, height: 1200 },
});
const page = await browser.newPage();
const cdp = await page.createCDPSession();
await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: DOWNLOADS, eventsEnabled: true });

await page.goto('https://grainrad.com/', { waitUntil: 'networkidle0', timeout: 60000 });
await sleep(2500);
// expand Processing / Post-Processing panels
await page.evaluate(() => { [...document.querySelectorAll('button')].find(b => b.textContent.trim() === '+Processing')?.click(); });
await page.evaluate(() => { [...document.querySelectorAll('button')].find(b => b.textContent.trim() === '+Post-Processing')?.click(); });
await sleep(300);

const setSlider = (label, value) => page.evaluate((label, value) => {
  const l = [...document.querySelectorAll('label')].find(l => l.textContent.trim() === label);
  const input = l.parentElement?.querySelector('input[type=range]');
  const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
  setter.call(input, String(value));
  input.dispatchEvent(new Event('input', { bubbles: true }));
  input.dispatchEvent(new Event('change', { bubbles: true }));
}, label, value);

const selectDropdown = async (labelText, optionText) => {
  await page.evaluate((labelText) => {
    const l = [...document.querySelectorAll('label')].find(e => e.textContent.trim() === labelText);
    let row = l.parentElement;
    for (let i = 0; i < 5 && row; i++) {
      const btn = [...row.querySelectorAll('button')].find(b => b.textContent.trim() && !b.textContent.includes('reset'));
      if (btn) { btn.click(); return; }
      row = row.parentElement;
    }
  }, labelText);
  await sleep(400);
  await page.evaluate((optionText) => {
    [...document.querySelectorAll('button')].find(b => b.textContent.trim() === optionText)?.click();
  }, optionText);
  await sleep(300);
};

const setToggle = (label, checked) => page.evaluate((label, checked) => {
  const l = [...document.querySelectorAll('label')].find(e => e.textContent.trim() === label);
  const row = l?.parentElement;
  const box = row && [...row.querySelectorAll('div')].find(d => d.className.includes('w-3.5') && d.className.includes('cursor-pointer'));
  if (box && !!box.querySelector('svg') !== checked) box.click();
}, label, checked);

// upload
const input = (await page.$$('input[type=file]'))[0];
await input.uploadFile(path.resolve(imagePath));
await sleep(3000);

// settings (see ../settings.json for the full list)
await setSlider('Output Width', ow);
await setSlider('Scale', 2);
await selectDropdown('Character Set', charset);
await selectDropdown('Mode', 'Mono');
await setToggle('Grain', false);
await setToggle('Bloom', false);
await sleep(6000); // software GL is slow; export itself is CPU-side

// export .txt
await page.evaluate(() => {
  [...document.querySelectorAll('button')].find(b => b.textContent.replace(/\s+/g, '') === 'Text.txt').click();
});
await sleep(300);
const before = new Set(fs.readdirSync(DOWNLOADS));
await page.evaluate(() => {
  [...document.querySelectorAll('button')].find(b => /^Export/.test(b.textContent.trim()) && !b.disabled).click();
});
let out = null;
for (let i = 0; i < 60; i++) {
  await sleep(500);
  const fresh = fs.readdirSync(DOWNLOADS).filter(f => !f.endsWith('.crdownload') && !before.has(f));
  if (fresh.length) { out = path.join(DOWNLOADS, fresh[0]); break; }
}
if (!out) { console.error('export failed'); process.exit(1); }
const dest = path.join(outDir, `grainrad-${charset.toLowerCase()}-ow${ow}.txt`);
fs.copyFileSync(out, dest);
console.log('wrote', dest);
await browser.close();

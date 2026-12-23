const studio = document.querySelector('#generate-form');
const submit = studio.querySelector('[type=submit]');
const copies = studio.querySelector('#copies');
const custom = copies.querySelector('input');
const ratios = studio.querySelector('#ratios');
const recent = document.querySelector('#recent');
const modes = document.querySelector('#modes');
const grammar = document.querySelector('#grammar');
const privacyCheck = studio.elements.sensitive;
const maskedDraft = document.querySelector('#masked-draft');
function classifyDraft(enabled) {
  privacyCheck.checked = enabled;
  try { sessionStorage.setItem('create.sensitive', String(enabled)); } catch {}
}
function maskDraft() {
  const mask = privacyCheck.checked && !document.documentElement.classList.contains('revealed') &&
    Boolean(grammar.value || studio.elements.prompt.value || studio.elements.title.value);
  maskedDraft.hidden = !mask;
  studio.classList.toggle('masked', mask);
  privacyCheck.disabled = mask;
}
privacyCheck.onchange = () => classifyDraft(privacyCheck.checked);
maskedDraft.querySelector('button').onclick = () => {
  for (const field of [studio.elements.prompt, grammar, studio.elements.title]) {
    field.value = '';
    field.dispatchEvent(new Event('input'));
  }
  picker.value = '';
  classifyDraft(privacyCheck.defaultChecked);
  maskDraft();
};
document.addEventListener('visibility-preference', maskDraft);
for (const field of [studio.elements.prompt, grammar]) {
  const key = 'create.draft.' + field.name;
  try { field.value = sessionStorage.getItem(key) || ''; } catch {}
  field.addEventListener('input', () => {
    try { sessionStorage.setItem(key, field.value); } catch {}
  });
}
const picker = document.querySelector('#import');
try {
  const saved = sessionStorage.getItem('create.sensitive');
  if (saved !== null) privacyCheck.checked = saved === 'true';
} catch {}
maskDraft();
const collections = document.querySelector('#collections');
let grammarCards = collections.querySelectorAll('[data-importable]');
function listGrammars() {
  const previous = picker.value;
  picker.length = 1;
  for (const card of grammarCards) {
    const id = (card.dataset.href || card.getAttribute('href')).split('/').pop();
    const masked = card.hasAttribute('data-private-text') && !document.documentElement.classList.contains('revealed');
    const option = new Option(masked ? 'Sensitive collection' : card.querySelector('.prompt').textContent,
      id, false, previous === id);
    option.disabled = masked;
    option.dataset.private = String(card.hasAttribute('data-private-text'));
    picker.add(option);
  }
}
listGrammars();
document.addEventListener('visibility-preference', listGrammars);
document.addEventListener('labels-changed', () => {
  refreshCollections();
  refreshImages();
  loadImages();
});
picker.onchange = async () => {
  const id = picker.value;
  const previous = grammar.value;
  if (!id) return;
  try {
    const response = await fetch('/api/gallery/' + encodeURIComponent(id) + '/grammar');
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (picker.value !== id || previous !== grammar.value) return;
    if (picker.selectedOptions[0]?.dataset.private === 'true') classifyDraft(true);
    grammar.value = data.grammar;
    maskDraft();
    grammar.dispatchEvent(new Event('input'));
  } catch {
    showToast('Could not import grammar', 'error');
  }
};
const preview = document.querySelector('#preview');
grammar.oninput = () => preview.replaceChildren();
document.querySelector('#preview-button').onclick = async function() {
  const text = grammar.value;
  try {
    await withButtonBusy(this, 'Expanding…', async () => {
      const samples = await postJson('/api/grammar-preview', {grammar: text});
      if (text !== grammar.value) return;
      preview.replaceChildren(...samples.map(sample => {
        const li = document.createElement('li');
        li.textContent = sample;
        return li;
      }));
    });
  } catch (error) {
    showToast(error.message, 'error');
  }
};
const batch = document.querySelector('#batch');
const count = document.querySelector('#count');
const automatic = document.querySelector('#automatic');
const temperature = document.querySelector('#temperature');
let mode = 'direct';
const batches = new Map();
const selected = group => group.querySelector('[aria-pressed=true]');
const defaultSize = selected(ratios).dataset.size;
function navigate() {
  const gallery = location.hash === '#gallery';
  document.querySelector('#gallery').hidden = !gallery;
  document.querySelector('#create').hidden = gallery;
  for (const link of document.querySelectorAll('.studio-head a')) {
    if (link.hash === (gallery ? '#gallery' : '#create')) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', navigate);
for (const link of document.querySelectorAll('.studio-head a')) {
  link.onclick = () => window.scrollTo(0, 0);
}
navigate();

function quantity() {
  return custom.valueAsNumber || Number(selected(copies)?.textContent || 1);
}
function updateAction() {
  const direct = mode === 'direct';
  const render = direct || automatic.checked;
  batch.hidden = count.disabled = direct;
  document.querySelector('#variation-options').hidden = temperature.disabled = mode !== 'variations';
  document.querySelector('#brief').hidden = studio.elements.prompt.disabled = mode === 'grammar';
  const fields = document.querySelector('#grammar-fields');
  fields.hidden = fields.disabled = mode !== 'grammar';
  copies.hidden = copies.disabled = !render;
  copies.querySelector('legend').textContent = direct ? 'Images' : 'Images per prompt';
  const n = (direct ? 1 : Number(count.value)) * (render ? quantity() : 1);
  submit.textContent = (render ? 'Generate ' : 'Create ') + n +
    (render ? ' image' : ' prompt') + (n === 1 ? '' : 's');
}
modes.onclick = event => {
  if (!event.target.dataset.mode) return;
  batches.set(mode, {quantity: quantity(), count: count.value, auto: automatic.checked});
  mode = event.target.dataset.mode;
  const saved = batches.get(mode) || {quantity: 1, count: 50, auto: false};
  count.value = saved.count;
  automatic.checked = saved.auto;
  const preset = Array.from(copies.querySelectorAll('button')).find(b => Number(b.textContent) === saved.quantity);
  custom.value = preset ? '' : saved.quantity;
  selectButton(copies, preset);
  selectButton(modes, event.target);
  document.querySelector('#hint').textContent = {
    direct: 'Render the exact text with Qwen Turbo. No prompt expansion.',
    variations: 'Muse Glimmer 1.5 expands your idea into prompts. Review them first or render automatically.',
    grammar: 'Preview three samples from a Tracery grammar without loading Muse Glimmer 1.5.'
  }[mode];
  updateAction();
};
count.oninput = automatic.onchange = updateAction;
function selectButton(group, target) {
  for (const btn of group.querySelectorAll('button')) btn.setAttribute('aria-pressed', btn === target);
  if (group === ratios) {
    ratios.querySelector('#ratio-resolution').textContent = resolutionLabel(target);
  }
}
function resolutionLabel(button) {
  return button.dataset.size.replace('x', ' × ') + ' px';
}
for (const button of ratios.querySelectorAll('button')) {
  button.title = resolutionLabel(button);
}
for (const group of [copies, ratios]) {
  selectButton(group, selected(group));
  group.addEventListener('click', event => {
    if (!event.target.matches('button')) return;
    if (group === copies) custom.value = '';
    selectButton(group, event.target);
    updateAction();
  });
}
custom.oninput = () => {
  selectButton(copies, custom.value ? null : copies.querySelector('button'));
  updateAction();
};
studio.onsubmit = async event => {
  event.preventDefault();
  if (!maskedDraft.hidden) return;
  const values = new FormData(studio);
  const [width, height] = selected(ratios).dataset.size.split('x').map(Number);
  const prompt = values.get('prompt');
  if (mode !== 'grammar' && !prompt.trim()) return showToast('Enter a prompt', 'error');
  const data = {prompt, width, height, images_per_prompt: copies.hidden ? 1 : quantity(),
    seed: values.get('seed') === '' ? null : Number(values.get('seed'))};
  let url = '/api/generate-direct';
  if (privacyCheck.checked) data.sensitive = true;
  if (mode === 'grammar') {
    url = '/api/generate-from-grammar';
    delete data.prompt;
    Object.assign(data, {grammar: grammar.value, title: values.get('title'),
      count: Number(count.value), generate_images: automatic.checked});
  } else if (mode === 'variations') {
    url = '/api/generate';
    Object.assign(data, {count: Number(count.value), temperature: Number(temperature.value),
      no_cache: document.querySelector('#no-cache').checked, generate_images: automatic.checked});
  }
  try {
    await withButtonBusy(submit, 'Queuing…', async () => {
      const result = await postJson(url, data);
      maskDraft();
      showToast(result.message, 'success');
    });
  } catch (error) {
    showToast(error.message, 'error');
  } finally {
    updateAction();
  }
};

let latest = 0;
async function refreshImages() {
  const revision = ++latest;
  try {
    const response = await fetch('/api/recent-images', {cache: 'no-store'});
    if (!response.ok) throw new Error();
    const images = await response.json();
    if (revision !== latest) return;
    const tiles = images.map(({run_id, filename, version, sensitive}) => {
      const tile = document.createElement('a');
      tile.dataset.sensitive = String(sensitive);
      tile.href = '/gallery/' + encodeURIComponent(run_id);
      const img = document.createElement('img');
      img.alt = 'View ' + filename;
      img.loading = 'lazy';
      img.src = tile.href + '/' + encodeURIComponent(filename) + '?v=' + version;
      tile.append(img);
      tile.onclick = event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey) return;
        event.preventDefault();
        inspectImage({run_id, filename}, img.src);
      };
      return tile;
    });
    recent.replaceChildren(...tiles);
    if (!tiles.length) recent.textContent = 'Your images will appear here as they finish.';
  } catch {
    if (revision === latest && !recent.children.length) recent.textContent = 'Recent images unavailable.';
  }
}
const es = connectSSE();
initQueuePanel(es);
let collectionVersion = 0;
let grammarVersion = 0;
function refreshCollections() {
  if (!collectionList.hidden) filterCollections();
  refreshGrammars();
}
async function refreshGrammars() {
  const current = ++grammarVersion;
  try {
    const response = await fetch('/api/collections', {cache: 'no-store'});
    if (!response.ok) throw new Error();
    const cards = await response.text();
    if (current !== grammarVersion) return;
    const template = document.createElement('template');
    template.innerHTML = cards;
    grammarCards = template.content.querySelectorAll('[data-importable]');
    listGrammars();
  } catch {
    showToast('Could not refresh galleries', 'error');
  }
}
async function filterCollections() {
  clearTimeout(collectionTimer);
  const current = ++collectionVersion;
  const params = new URLSearchParams();
  const status = collectionList.querySelector('.subtitle');
  status.setAttribute('role', 'status');
  if (!readCollections(params)) {
    status.textContent = 'Choose an end date on or after the start date.';
    collections.replaceChildren();
    paintSelection();
    return;
  }
  if (!params.has('scope')) params.set('scope', 'all');
  try {
    const response = await fetch('/api/collections?' + params, {cache:'no-store'});
    if (!response.ok) throw new Error();
    const cards = await response.text();
    if (current !== collectionVersion) return;
    collections.innerHTML = cards;
    const count = collections.querySelectorAll('.card').length;
    if (!count) collections.replaceChildren();
    status.textContent = count ? count + (count === 1 ? ' collection' : ' collections') : 'No matching collections.';
  } catch {
    if (current !== collectionVersion) return;
    collections.replaceChildren();
    status.textContent = 'Could not load collections.';
  } finally {
    if (current === collectionVersion) paintSelection();
  }
}
es.addEventListener('task_completed', refreshGrammars);
es.addEventListener('task_log', event => {
  const {timestamp, message} = JSON.parse(event.data);
  appendLog(timestamp, message);
});
for (const event of ['status', 'image_ready', 'task_completed']) es.addEventListener(event, refreshImages);
refreshImages();

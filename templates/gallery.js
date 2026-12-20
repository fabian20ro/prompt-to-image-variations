const views = document.querySelector('#gallery-views');
const grid = document.querySelector('#image-grid');
const more = document.querySelector('#more-images');
const imageStatus = document.querySelector('#image-status');
const viewer = document.querySelector('#viewer');
document.body.append(viewer);
const info = document.querySelector('#render-info');
const caption = document.querySelector('#render-prompt');
const actions = document.querySelector('#reuse-actions');
const replaceDraft = document.querySelector('#replace-draft');
const validSize = value => Number.isInteger(value) && value >= 64 && value <= 4096 && value % 16 === 0;
const hasSize = detail => validSize(detail.width) && validSize(detail.height);
function renderActions(detail, request) {
  const status = document.querySelector('#render-status');
  const fresh = document.querySelector('#new-seed');
  const same = document.querySelector('#same-seed');
  const enabled = detail.prompt.trim() && detail.prompt.length <= 5000;
  const canRepeat = detail.model === 'qwen-image-2.1-turbo' &&
    Number.isInteger(detail.seed) && detail.seed >= 0 && detail.seed < 2 ** 32;
  status.textContent = '';
  actions.hidden = false;
  for (const button of actions.querySelectorAll('[data-target]')) {
    button.disabled = !enabled;
    button.onclick = () => reuse(detail, button.dataset.target);
  }
  fresh.disabled = !enabled || !hasSize(detail);
  same.disabled = fresh.disabled || !canRepeat;
  if (same.disabled) status.textContent = 'Reproduction requires the original Turbo prompt, size and seed.';
  fresh.onclick = same.onclick = async event => {
    const seed = event.currentTarget === same ? detail.seed : null;
    fresh.disabled = same.disabled = true;
    status.textContent = 'Queuing…';
    try {
      await postJson('/api/generate-direct', {prompt: detail.prompt, width: detail.width,
        height: detail.height, images_per_prompt: 1, seed, sensitive: detail.sensitive});
      if (request === selection) viewer.close();
      showToast('Queued in a new collection', 'success');
    } catch (error) {
      if (request !== selection) return;
      status.textContent = error.message;
      fresh.disabled = false;
      same.disabled = !canRepeat;
    }
  };
}
function reuse(detail, target) {
  const field = studio.elements.prompt;
  function applyDraft() {
    viewer.close();
    modes.querySelector('[data-mode="' + target + '"]').click();
    copies.querySelector('button').click();
    automatic.checked = false;
    studio.elements.seed.value = '';
    const size = hasSize(detail) ?
      detail.width + 'x' + detail.height : defaultSize;
    ratios.querySelector('.original-size')?.remove();
    let button = ratios.querySelector('[data-size="' + size + '"]');
    if (!button) {
      button = document.createElement('button');
      button.type = 'button';
      button.className = 'original-size';
      button.dataset.size = size;
      button.textContent = size.replace('x', ' × ');
      ratios.append(button);
    }
    button.click();
    classifyDraft(detail.sensitive || privacyCheck.checked);
    field.value = detail.prompt;
    maskDraft();
    field.dispatchEvent(new Event('input'));
    location.hash = 'create';
    navigate();
    field.focus();
  }
  if (!field.value || field.value === detail.prompt) return applyDraft();
  actions.hidden = true;
  replaceDraft.hidden = false;
  document.querySelector('#keep').focus();
  document.querySelector('#replace').onclick = applyDraft;
  document.querySelector('#keep').onclick = () => {
    actions.hidden = false;
    replaceDraft.hidden = true;
    actions.querySelector('[data-target="' + target + '"]').focus();
  };
}
document.querySelector('#close-viewer').onclick = () => viewer.close();
let cursor = null;
let revision = 0;
let selection = 0;
document.addEventListener('labels-changed', event => {
  if (viewer.open && [].concat(event.detail).includes(viewer.dataset.run)) viewer.close();
});
const favorite = document.querySelector('#favorite');
const markImage = document.querySelector('#mark-image');
const favorites = document.querySelector('#favorites');
const searchBox = document.querySelector('#prompt-search');
const collectionFilter = document.querySelector('#filter-collection');
const orientationFilter = document.querySelector('#filter-orientation');
function setupFilters(panel, refresh) {
  const controls = document.querySelector('#common-filters').content.cloneNode(true);
  const details = controls.querySelector('details');
  const options = details.querySelector('.filter-options');
  options.append(...panel.querySelectorAll(':scope > button ~ label'));
  panel.querySelector('button').before(controls);
  panel.append(details);
  panel.addEventListener('change', event => {
    if (event.target.type !== 'search') refresh();
  });
  return params => {
    let count = 0;
    for (const field of panel.querySelectorAll('select,input')) {
      if (field.type === 'checkbox' && !field.checked) continue;
      if (!field.value) continue;
      if (field.name) params.set(field.name, field.type === 'checkbox' ? 'true' : field.value);
      if (details.contains(field)) count++;
    }
    details.querySelector('summary').textContent = count ? 'More filters · ' + count : 'More filters';
    return !params.has('start') || !params.has('end') || params.get('start') <= params.get('end');
  };
}
const imagePanel = document.querySelector('#image-filters');
const readImages = setupFilters(imagePanel, resetResults);
const collectionList = document.querySelector('#collection-list');
collectionList.prepend(document.querySelector('#collection-controls').content.cloneNode(true));
const collectionPanel = document.querySelector('#collection-filters');
const readCollections = setupFilters(collectionPanel, filterCollections);
let collectionTimer;
collectionPanel.querySelector('[type=search]').oninput = () => {
  ++collectionVersion;
  clearTimeout(collectionTimer);
  collectionTimer = setTimeout(filterCollections, 250);
};
collectionPanel.querySelector('button').onclick = () => {
  for (const field of collectionPanel.querySelectorAll('input,select')) {
    if (field.type === 'checkbox') field.checked = false;
    else field.value = '';
  }
  filterCollections();
};
let searchTimer;
searchBox.oninput = () => {
  clearTimeout(searchTimer);
  ++revision;
  more.disabled = true;
  searchTimer = setTimeout(resetResults, 250);
};
document.querySelector('#reset-filters').onclick = () => {
  for (const field of imagePanel.querySelectorAll('input,select')) field.value = '';
  favorites.ariaPressed = 'false';
  resetResults();
};
favorites.onclick = () => {
  favorites.ariaPressed = String(favorites.ariaPressed !== 'true');
  resetResults();
};
viewer.onclose = () => {
  if (location.hash === '#gallery' && document.activeElement === document.body) favorites.focus();
};
function resetResults() {
  clearTimeout(searchTimer);
  loaded = [];
  cursor = null;
  loadImages();
}
async function inspectImage(item, src) {
  const request = ++selection;
  viewer.dataset.sensitive = 'true';
  viewer.dataset.run = item.run_id;
  markImage.hidden = true;
  favorite.hidden = true;
  replaceDraft.hidden = true;
  actions.hidden = true;
  viewer.querySelector('img').src = src;
  document.querySelector('#open-run').href = '/gallery/' + encodeURIComponent(item.run_id);
  caption.textContent = '';
  info.textContent = 'Loading…';
  viewer.showModal();
  try {
    const url = '/api/images/' + encodeURIComponent(item.run_id) + '/' + encodeURIComponent(item.filename);
    const response = await fetch(url, {cache:'no-store'});
    if (!response.ok) throw new Error();
    const detail = await response.json();
    if (request !== selection) return;
    info.textContent = [detail.width && detail.height && detail.width + ' × ' + detail.height,
      detail.seed != null && 'Seed ' + detail.seed, detail.model].filter(Boolean).join(' · ');
    caption.textContent = detail.prompt || 'No saved prompt';
    renderActions(detail, request);
    function updateSensitivity() {
      viewer.dataset.sensitive = String(detail.sensitive);
      markImage.hidden = false;
      markImage.disabled = detail.collection_sensitive;
      markImage.textContent = detail.collection_sensitive ? 'Sensitive collection' :
        detail.sensitive ? 'Mark safe' : 'Mark sensitive';
    }
    updateSensitivity();
    markImage.onclick = async () => {
      markImage.disabled = true;
      try {
        detail.sensitive = await window.saveSensitivity(url, !detail.sensitive, item.run_id);
        if (request === selection) updateSensitivity();
        refreshImages();
        refreshCollections();
        enterGallery();
      } catch {
        if (request === selection) {
          markImage.disabled = false;
          showToast('Could not update sensitivity', 'error');
        }
      }
    };
    favorite.ariaPressed = String(detail.favorite);
    favorite.hidden = favorite.disabled = false;
    favorite.onclick = async () => {
      favorite.disabled = true;
      try {
        const result = await fetch(url + '/favorite', {
          method:'PUT', headers:{'Content-Type':'application/json'},
          body:JSON.stringify(favorite.ariaPressed !== 'true')
        });
        if (!result.ok) throw new Error();
        const saved = await result.json();
        if (request === selection) favorite.ariaPressed = String(saved.favorite);
        enterGallery();
      } catch {
        if (request === selection) document.querySelector('#render-status').textContent = 'Could not update favorite.';
      } finally {
        if (request === selection) favorite.disabled = false;
      }
    };
  } catch {
    if (request === selection) info.textContent = 'Image details unavailable.';
  }
}
const keyFor = item => item.run_id + '/' + item.filename;
function syncGrid(items) {
  const tiles = new Map(Array.from(grid.children, tile => [tile.dataset.key, tile]));
  const keys = new Set(items.map(keyFor));
  for (const [key, tile] of tiles) if (!keys.has(key)) tile.remove();
  for (const [index, item] of items.entries()) {
    const key = keyFor(item);
    const tile = tiles.get(key) || document.createElement('button');
    if (!tile.dataset.key) {
      tile.dataset.key = key;
      const image = document.createElement('img');
      image.loading = 'lazy';
      image.alt = 'View ' + item.filename + ' in ' + item.run_id;
      tile.append(image);
      tile.onclick = () => inspectImage(item, image.src);
    }
    const image = tile.firstElementChild;
    tile.dataset.version = item.version;
    tile.dataset.favorite = String(item.favorite);
    tile.dataset.sensitive = String(item.sensitive);
    tile.setAttribute('aria-label', (item.favorite ? 'Favorite: ' : '') + image.alt);
    const src = '/gallery/' + encodeURIComponent(item.run_id) + '/' +
      encodeURIComponent(item.filename) + '?v=' + item.version;
    if (image.getAttribute('src') !== src) image.src = src;
    if (grid.children[index] !== tile) grid.insertBefore(tile, grid.children[index] || null);
  }
}
let loaded = [];
async function loadImages(append = false) {
  const request = ++revision;
  const params = new URLSearchParams();
  if (favorites.ariaPressed === 'true') params.set('favorites', 'true');
  if (searchBox.value.trim()) params.set('q', searchBox.value.trim());
  if (collectionFilter.value) params.set('collection', collectionFilter.value);
  if (orientationFilter.value) params.set('orientation', orientationFilter.value);
  if (!readImages(params)) {
    imageStatus.textContent = 'Choose an end date on or after the start date.';
    more.hidden = true;
    syncGrid([]);
    paintSelection();
    return;
  }
  const filtered = params.size > 0;
  more.disabled = true;
  imageStatus.textContent = 'Loading…';
  try {
    // On reconnect, refill through the oldest loaded item, including new arrivals.
    const keepPage = loaded.length > 40 || (loaded.length === 40 && grid.querySelector('[aria-pressed=true]'));
    const oldest = keepPage ? keyFor(loaded.at(-1)) : null;
    const items = append ? [...loaded] : [];
    let next = append ? cursor : null;
    do {
      if (next) params.set('cursor', next);
      const url = '/api/images' + (params.size ? '?' + params : '');
      const response = await fetch(url, {cache:'no-store'});
      if (!response.ok) throw new Error();
      const page = await response.json();
      if (request !== revision) return;
      if (!next) {
        const selected = collectionFilter.value;
        const names = new Set(page.collections);
        if (selected) names.add(selected);
        collectionFilter.replaceChildren(new Option('All collections', ''),
          ...Array.from(names, name => new Option(name, name)));
        collectionFilter.value = selected;
      }
      items.push(...page.items);
      next = page.next_cursor;
      if (append || !oldest || page.items.some(item => keyFor(item) === oldest) ||
          items.length > loaded.length + 40) break;
    } while (next);
    loaded = [...new Map(items.map(item => [keyFor(item), item])).values()];
    syncGrid(loaded);
    paintSelection();
    cursor = next;
    more.hidden = !cursor;
    more.textContent = 'Load more';
    imageStatus.textContent = grid.children.length ? '' : filtered
      ? 'No matching images.' : 'No images yet. Create your first image in Create.';
  } catch {
    if (request !== revision) return;
    imageStatus.textContent = 'Could not load images.';
    more.textContent = 'Retry';
    more.hidden = false;
  } finally {
    if (request === revision) more.disabled = false;
  }
}
more.onclick = () => loadImages(Boolean(cursor));
views.onclick = event => {
  if (!event.target.matches('button')) return;
  selectButton(views, event.target);
  const images = event.target === views.firstElementChild;
  document.querySelector('#collection-list').hidden = images;
  document.querySelector('#image-list').hidden = !images;
  paintSelection();
  if (images) loadImages();
  else filterCollections();
};
for (const event of ['image_ready', 'task_completed', 'status']) es.addEventListener(event, enterGallery);
function enterGallery() {
  if (location.hash !== '#gallery') return;
  if (collectionList.hidden) loadImages();
  else filterCollections();
}
window.addEventListener('hashchange', enterGallery);
enterGallery();

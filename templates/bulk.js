const startSelection = document.querySelector('#start-selection');
const bulkBar = document.querySelector('#bulk-bar');
const selectLoaded = document.querySelector('#select-loaded');
const cancelSelection = document.querySelector('#cancel-selection');
const chosen = new Map();
const bulkResult = document.querySelector('#bulk-result');
let anchor = null;
let saving = false;

function selectable() {
  if (!collectionList.hidden) {
    return Array.from(collections.querySelectorAll('a.card:not(.archive)'), tile => {
      const run_id = tile.querySelector('[data-collection]').dataset.collection;
      return {key:run_id, item:{run_id}, tile};
    });
  }
  return Array.from(grid.children, tile => {
    const {key, version} = tile.dataset;
    const [run_id, filename] = key.split('/');
    return {key: key + ':' + version, item: {run_id, filename, version}, tile};
  });
}
function paintSelection() {
  const entries = selectable();
  startSelection.hidden = !bulkBar.hidden || !entries.length;
  startSelection.disabled = saving;
  collections.classList.toggle('selecting', !bulkBar.hidden && !collectionList.hidden);
  for (const button of bulkBar.querySelectorAll('[data-action$="favorite"]')) {
    button.hidden = !collectionList.hidden;
  }
  const keys = new Set(entries.map(entry => entry.key));
  for (const key of chosen.keys()) if (!keys.has(key)) chosen.delete(key);
  if (!keys.has(anchor)) anchor = null;
  for (const {tile, key} of entries) {
    if (tile.tagName === 'A') {
      if (bulkBar.hidden) {
        tile.removeAttribute('role');
        tile.removeAttribute('tabindex');
        if (tile.dataset.href) tile.setAttribute('href', tile.dataset.href);
      } else {
        if (tile.hasAttribute('href')) tile.dataset.href = tile.getAttribute('href');
        tile.removeAttribute('href');
        tile.role = 'button';
        tile.tabIndex = 0;
      }
    }
    if (bulkBar.hidden) tile.removeAttribute('aria-pressed');
    else tile.ariaPressed = String(chosen.has(key));
  }
  bulkBar.querySelector('strong').textContent = chosen.size + ' selected';
  selectLoaded.textContent = chosen.size && chosen.size === entries.length ? 'Clear selection' : 'Select loaded';
  for (const button of bulkBar.querySelectorAll('button')) {
    button.disabled = saving || (button.hasAttribute('data-action') && !chosen.size);
  }
}
function stopSelection() {
  bulkResult.textContent = '';
  chosen.clear();
  anchor = null;
  bulkBar.hidden = true;
  paintSelection();
}
startSelection.onclick = () => {
  bulkBar.hidden = false;
  paintSelection();
  selectLoaded.focus();
};
cancelSelection.onclick = () => {
  stopSelection();
  startSelection.focus();
};
selectLoaded.onclick = () => {
  const entries = selectable();
  if (chosen.size === entries.length) chosen.clear();
  else for (const {key, item} of entries) chosen.set(key, item);
  anchor = null;
  paintSelection();
};
document.addEventListener('keydown', event => {
  if (bulkBar.hidden || saving) return;
  if (event.target.matches('#collections [aria-pressed]') && ['Enter', ' '].includes(event.key)) {
    event.preventDefault();
    event.target.click();
  }
  if (event.key === 'Escape') cancelSelection.click();
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'a' &&
      event.target.closest('#image-grid, #bulk-bar, #collections')) {
    event.preventDefault();
    for (const {key, item} of selectable()) chosen.set(key, item);
    paintSelection();
  }
});
for (const panel of [imagePanel, collectionPanel]) {
  function invalidate() {
    if (panel === imagePanel) {
      loaded = [];
      cursor = null;
      more.hidden = true;
      grid.replaceChildren();
    } else {
      collections.replaceChildren();
    }
    stopSelection();
  }
  panel.addEventListener('input', invalidate, true);
  panel.addEventListener('click', event => {
    if (event.target.closest('button')) invalidate();
  }, true);
}
views.addEventListener('click', stopSelection, true);
window.addEventListener('hashchange', stopSelection);
function pickTile(event) {
  if (bulkBar.hidden) return;
  event.preventDefault();
  event.stopPropagation();
  if (saving) return;
  const entries = selectable();
  const end = entries.findIndex(entry => entry.tile.contains(event.target));
  if (end < 0) return;
  const start = event.shiftKey ? entries.findIndex(entry => entry.key === anchor) : -1;
  if (start >= 0) {
    for (const {key, item} of entries.slice(Math.min(start,end), Math.max(start,end)+1)) chosen.set(key, item);
  } else {
    const {key, item} = entries[end];
    if (chosen.has(key)) chosen.delete(key);
    else chosen.set(key, item);
    anchor = key;
  }
  paintSelection();
}
grid.addEventListener('click', pickTile, true);
collections.addEventListener('click', pickTile, true);
bulkBar.onclick = async event => {
  const action = event.target.dataset.action;
  if (!action || saving || !chosen.size) return;
  saving = true;
  bulkResult.textContent = 'Saving…';
  paintSelection();
  const pending = [...chosen];
  const kind = collectionList.hidden ? 'images' : 'collections';
  const changed = new Set();
  const errors = new Set();
  let updated = 0;
  try {
    for (let offset = 0; offset < pending.length; offset += 500) {
      const batch = pending.slice(offset, offset + 500);
      const items = batch.map(([, item]) => item);
      const {failed} = await postJson('/api/' + kind + '/bulk', {action, items});
      const skipped = new Map(failed.map(error => [error.index, error.reason]));
      batch.forEach(([key, item], index) => {
        if (skipped.has(index)) {
          errors.add(skipped.get(index));
          return;
        }
        updated++;
        chosen.delete(key);
        changed.add(item.run_id);
      });
    }
  } catch {
    errors.add('Could not confirm changes. Try again.');
  } finally {
    if (changed.size && ['sensitive', 'safe'].includes(action)) {
      window.broadcastLabels([...changed]);
      refreshImages();
      refreshGrammars();
    }
    if (collectionList.hidden) await loadImages();
    else await filterCollections();
    saving = false;
    const report = updated + ' updated';
    if (errors.size && !bulkBar.hidden) {
      bulkResult.textContent = report + ', ' + (pending.length - updated) + ' not confirmed. ' + [...errors].join('. ');
    } else {
      showToast(report, 'success');
      if (!bulkBar.hidden) cancelSelection.onclick();
    }
    paintSelection();
  }
};

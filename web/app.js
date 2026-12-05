const get = (id) => document.getElementById(id);
const form = get('measurements');
const button = get('predict-button');
const errorText = get('form-error');
let workspace;
let inputVersion = 0;

function element(tag, text, css) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (css) node.className = css;
  return node;
}

function navigate() {
  const current = location.hash === '#performance' ? 'performance' : 'predict';
  get('prediction-page').hidden = current !== 'predict';
  get('performance-page').hidden = current !== 'performance';
  document.querySelectorAll('[data-page]').forEach((item) => {
    if (item.dataset.page === current) item.setAttribute('aria-current', 'page');
    else item.removeAttribute('aria-current');
  });
}

function addField(field) {
  const label = element('label', undefined, `field${field.unit ? ' with-unit' : ''}`);
  const wrap = element('span', undefined, 'field-input');
  const input = element(field.kind === 'category' ? 'select' : 'input');
  input.name = field.name;
  if (field.kind === 'category') {
    input.append(new Option('Select if known', ''));
    field.options.forEach((value) => input.append(new Option(value, value)));
  } else {
    input.type = 'number';
    input.step = 'any';
    input.placeholder = '—';
    if (field.group === 'oct') input.min = '0';
    if (field.unit) input.setAttribute('aria-describedby', `unit-${field.name}`);
  }
  label.append(element('span', field.short || field.label, 'field-name'));
  if (field.short) input.setAttribute('aria-label', `${field.short} — ${field.label}`);
  if (field.short) label.title = field.label;
  wrap.append(input);
  if (field.unit) {
    const unit = element('span', field.unit, 'field-unit');
    unit.id = `unit-${field.name}`;
    wrap.append(unit);
  }
  label.append(wrap);
  get(`${field.group}-fields`).append(label);
}

function clearResult() {
  inputVersion += 1;
  get('result-empty').hidden = false;
  get('result-body').hidden = true;
  errorText.hidden = true;
}

function showResult(result) {
  get('group-label').textContent = result.group;
  const scores = get('scores');
  scores.replaceChildren();
  const ordered = [...result.scores].sort((a, b) => b.score - a.score);
  ordered.forEach(({ group, score }) => {
    const item = element('div');
    const line = element('div', undefined, 'score-line');
    line.append(element('span', group), element('span', `${(score * 100).toFixed(1)}%`));
    const track = element('span', undefined, 'score-track');
    const fill = element('span', undefined, 'score-fill');
    track.setAttribute('aria-hidden', 'true');
    fill.style.width = `${score * 100}%`;
    track.append(fill);
    item.append(line, track);
    scores.append(item);
  });
  const missing = workspace.fields.length - result.provided;
  get('score-note').textContent = missing ? `${missing} blank ${missing === 1 ? 'field' : 'fields'} handled by the model.` : 'All input fields provided.';
  get('result-empty').hidden = true;
  get('result-body').hidden = false;
}

function panel(title, css = '') {
  const node = element('section', undefined, `panel ${css}`);
  node.append(element('h2', title));
  return node;
}

function showPerformance() {
  const target = get('performance-content');
  const holdout = panel('Holdout evaluation', 'metrics-panel');
  target.append(holdout);
  if (!workspace.ready) {
    holdout.append(element('p', 'Train and evaluate a checkpoint to populate this view.'));
    return;
  }
  if (workspace.holdout) {
    const test = workspace.holdout;
    holdout.append(element('p', `${test.test_rows.toLocaleString()} observations · ${test.test_ids.toLocaleString()} held-out IDs · ${test.overlapping_ids} shared IDs`));
    const metrics = element('div', undefined, 'metrics-strip');
    Object.entries({
      macro_f1: 'Macro-F1',
      macro_precision: 'Macro precision',
      macro_recall: 'Macro recall',
      macro_roc_auc_ovr: 'Macro ROC AUC',
      accuracy: 'Accuracy',
    })
      .filter(([key]) => Number.isFinite(test.scores[key]))
      .forEach(([key, label]) => {
        const card = element('div', undefined, 'metric');
        card.append(element('span', label), element('strong', `${(test.scores[key] * 100).toFixed(1)}%`));
        const interval = test.intervals_95_percent[key];
        if (interval) {
          card.append(element('small', `95% CI ${(interval[0] * 100).toFixed(1)}–${(interval[1] * 100).toFixed(1)}%`));
        }
        metrics.append(card);
      });
    holdout.append(metrics);
  } else {
    holdout.append(element('p', 'Run the holdout evaluation for the loaded checkpoint.'));
  }

  const validation = panel('Grouped validation');
  validation.append(element('p', 'Mean scores from the five training folds.'));
  const table = element('table');
  const header = table.createTHead().insertRow();
  ['Model', 'Macro-F1', 'Bal. acc.'].forEach((col) => {
    const heading = element('th', col);
    heading.scope = 'col';
    header.append(heading);
  });
  const body = table.createTBody();
  workspace.comparison.forEach((model) => {
    const row = body.insertRow();
    if (model.model === workspace.model) row.className = 'selected';
    [model.model, model.macro_f1.toFixed(3), model.balanced_accuracy.toFixed(3)]
      .forEach((value) => { row.insertCell().textContent = value; });
  });
  const scroll = element('div', undefined, 'table-scroll');
  scroll.append(table);
  validation.append(scroll);
  target.append(validation);

  if (workspace.holdout) {
    const confusion = panel('Confusion matrix');
    const image = element('img');
    image.src = '/charts/confusion.png';
    image.alt = 'Holdout confusion matrix showing observed and predicted VA group counts.';
    confusion.append(image);
    target.append(confusion);

    if (Number.isFinite(workspace.holdout.scores.macro_roc_auc_ovr)) {
      const roc = panel('One-vs-rest ROC curves');
      const rocImage = element('img');
      rocImage.src = '/charts/roc.png';
      rocImage.alt = 'Held-out one-vs-rest ROC curves for each visual acuity group.';
      roc.append(rocImage);
      target.append(roc);
    }
  }
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  clearResult();
  const requestVersion = inputVersion;
  button.disabled = true;
  const data = Object.fromEntries(new FormData(form));
  try {
    const response = await fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || 'Prediction could not be completed.');
    if (requestVersion === inputVersion) showResult(payload);
  } catch (error) {
    if (requestVersion === inputVersion) {
      errorText.textContent = error.message;
      errorText.hidden = false;
    }
  } finally {
    button.disabled = !workspace.ready;
  }
});

form.addEventListener('input', clearResult);
form.addEventListener('reset', clearResult);
get('load-example').addEventListener('click', () => {
  workspace.fields.forEach((field) => {
    form.elements.namedItem(field.name).value = field.example ?? '';
  });
  clearResult();
});
window.addEventListener('hashchange', navigate);
navigate();

async function start() {
  try {
    const response = await fetch('/api/workspace');
    if (!response.ok) throw new Error('Unable to load the workspace.');
    workspace = await response.json();
    workspace.fields.forEach(addField);
    get('status').textContent = workspace.ready ? 'Model ready' : 'Checkpoint required';
    get('status-dot').classList.toggle('online', workspace.ready);
    get('model-name').textContent = workspace.model ?? 'Training required';
    get('load-example').disabled = !workspace.ready;
    button.disabled = !workspace.ready;
    showPerformance();
  } catch (error) {
    get('status').textContent = 'Workspace unavailable';
    get('model-name').textContent = error.message;
  }
}

start();

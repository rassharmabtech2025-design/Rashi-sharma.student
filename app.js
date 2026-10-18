const slots = [
  { id: 'A-01', zone: 'A', occupied: true }, { id: 'A-02', zone: 'A', occupied: true },
  { id: 'A-03', zone: 'A', occupied: false }, { id: 'A-04', zone: 'A', occupied: true },
  { id: 'A-05', zone: 'A', occupied: false }, { id: 'A-06', zone: 'A', occupied: true },
  { id: 'A-07', zone: 'A', occupied: true }, { id: 'A-08', zone: 'A', occupied: false },
  { id: 'B-01', zone: 'B', occupied: true }, { id: 'B-02', zone: 'B', occupied: false },
  { id: 'B-03', zone: 'B', occupied: true }, { id: 'B-04', zone: 'B', occupied: true },
  { id: 'B-05', zone: 'B', occupied: false }, { id: 'B-06', zone: 'B', occupied: true },
  { id: 'B-07', zone: 'B', occupied: true }, { id: 'C-01', zone: 'C', occupied: true },
  { id: 'C-02', zone: 'C', occupied: false }, { id: 'C-03', zone: 'C', occupied: true },
  { id: 'C-04', zone: 'C', occupied: true }, { id: 'C-05', zone: 'C', occupied: true }
];

let guidedSlot = '';
let impactPending = false;
let smokeAlertZone = '';
let vibrationVehicle = '';
let toastTimer;

const byId = (id) => document.getElementById(id);
const parkingGrid = byId('parkingGrid');

function renderParking() {
  const filter = byId('zoneFilter').value;
  const visible = slots.filter((slot) => filter === 'all' || slot.zone === filter);
  parkingGrid.replaceChildren();
  let lastZone = '';

  visible.forEach((slot) => {
    if (filter === 'all' && slot.zone !== lastZone) {
      lastZone = slot.zone;
      const divider = document.createElement('div');
      divider.className = 'zone-divider';
      divider.textContent = `ZONE ${slot.zone}`;
      parkingGrid.append(divider);
    }

    const button = document.createElement('button');
    button.type = 'button';
    button.className = `slot ${slot.occupied ? 'occupied' : 'available'}${guidedSlot === slot.id ? ' guided' : ''}`;
    button.textContent = slot.id;
    button.disabled = slot.occupied;
    button.setAttribute('aria-label', `${slot.id}, ${slot.occupied ? 'occupied' : 'available'}`);
    if (!slot.occupied) button.addEventListener('click', () => guideToSlot(slot));
    parkingGrid.append(button);
  });
}

function updateParkingSummary() {
  const occupied = slots.filter((slot) => slot.occupied).length;
  const available = slots.length - occupied;
  byId('availableCount').textContent = available;
  byId('occupiedCount').textContent = occupied;
  byId('totalCount').textContent = slots.length;
  const occupancyRate = Math.round((occupied / slots.length) * 100);
  byId('occupancyRate').textContent = `${occupancyRate}%`;
  byId('occupancyBar').style.width = `${occupancyRate}%`;
  byId('occupancyBar').parentElement.setAttribute('aria-valuenow', occupancyRate);
  byId('forecastCount').textContent = Math.max(0, Math.min(slots.length, available + (available > 3 ? -1 : 1)));
}

function guideToSlot(slot) {
  guidedSlot = slot.id;
  byId('routeText').textContent = `Suggested route: Entrance → Zone ${slot.zone} → Space ${slot.id}.`;
  renderParking();
  addActivity(`Driver guided to available space ${slot.id}.`, 'normal');
  showToast(`Route to ${slot.id} selected.`);
}

function addActivity(message, severity) {
  const list = byId('activityList');
  const empty = list.querySelector('.activity-empty');
  if (empty) empty.remove();

  const row = document.createElement('div');
  row.className = 'activity-row';
  const marker = document.createElement('span');
  marker.className = `activity-marker${severity === 'alert' ? ' alert' : severity === 'warning' ? ' warning' : ''}`;
  const text = document.createElement('span');
  text.className = 'activity-message';
  text.textContent = message;
  const time = document.createElement('time');
  time.className = 'activity-time';
  time.dateTime = new Date().toISOString();
  time.textContent = new Intl.DateTimeFormat(undefined, { hour: '2-digit', minute: '2-digit' }).format(new Date());
  row.append(marker, text, time);
  list.prepend(row);
}

function updateSafetyStatus() {
  const activeAlert = document.querySelector('.module-result.alert-result, .module-result.warning-result');
  byId('safetyStatus').textContent = activeAlert ? 'Attention needed' : 'All clear';
  byId('safetyStatus').classList.toggle('status-alert', Boolean(activeAlert));
  byId('safetyStatusBar').style.width = activeAlert ? '40%' : '100%';
  byId('safetyStatusBar').style.background = activeAlert ? '#e7a34b' : '#4cc78e';
}

function showToast(message) {
  const toast = byId('toast');
  toast.textContent = message;
  toast.classList.add('visible');
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toast.classList.remove('visible'), 2600);
}

byId('currentDate').textContent = new Intl.DateTimeFormat(undefined, {
  weekday: 'short', month: 'short', day: 'numeric', year: 'numeric'
}).format(new Date());

renderParking();
updateParkingSummary();
byId('zoneFilter').addEventListener('change', renderParking);

byId('clearRoute').addEventListener('click', () => {
  guidedSlot = '';
  byId('routeText').textContent = 'Select an available space to see a suggested route.';
  renderParking();
});

byId('alcoholReading').addEventListener('input', (event) => {
  byId('alcoholValue').textContent = event.target.value;
});

byId('checkAlcohol').addEventListener('click', () => {
  const reading = Number(byId('alcoholReading').value);
  const result = byId('alcoholResult');
  if (reading >= 50) {
    result.className = 'module-result warning-result';
    result.textContent = 'Demo threshold exceeded. Provide a warning and request a verified assessment.';
    addActivity(`Preliminary alcohol sensor demo exceeded its example threshold (${reading} units).`, 'warning');
    showToast('Demo warning: threshold exceeded.');
  } else {
    result.className = 'module-result safe-result';
    result.textContent = 'No demo warning at this reading. This is not a safety clearance.';
    addActivity(`Preliminary alcohol sensor demo reading: ${reading} units.`, 'normal');
    showToast('Demo reading checked.');
  }
  updateSafetyStatus();
});

byId('triggerSmoke').addEventListener('click', () => {
  const selectedZone = byId('smokeZone').value;
  const result = byId('smokeResult');
  const button = byId('triggerSmoke');
  if (result.classList.contains('alert-result')) {
    result.className = 'module-result neutral-result';
    result.textContent = 'Demo alert cleared. All zones clear.';
    button.textContent = 'Simulate alert';
    addActivity(`Simulated smoke/fire alert in Zone ${smokeAlertZone} cleared.`, 'normal');
    smokeAlertZone = '';
  } else {
    smokeAlertZone = selectedZone;
    result.className = 'module-result alert-result';
    result.textContent = `Simulated smoke alert in Zone ${smokeAlertZone}. Notify on-site security and investigate.`;
    button.textContent = 'Clear demo alert';
    addActivity(`Simulated smoke/fire alert reported in Zone ${smokeAlertZone}.`, 'alert');
  }
  updateSafetyStatus();
  showToast(result.classList.contains('alert-result') ? `Simulated alert: Zone ${smokeAlertZone}.` : 'Demo smoke alert cleared.');
});

byId('triggerVibration').addEventListener('click', () => {
  const selectedVehicle = byId('vehicleSelect').value;
  const result = byId('theftResult');
  const button = byId('triggerVibration');
  if (result.classList.contains('warning-result')) {
    result.className = 'module-result neutral-result';
    result.textContent = 'Vehicle watch is active.';
    button.textContent = 'Simulate unusual vibration →';
    addActivity(`Vibration event for ${vibrationVehicle} cleared after verification.`, 'normal');
    vibrationVehicle = '';
  } else {
    vibrationVehicle = selectedVehicle;
    result.className = 'module-result warning-result';
    result.textContent = `Unusual vibration simulated for ${vibrationVehicle}. Verify activity before escalating.`;
    button.textContent = 'Clear vibration event';
    addActivity(`Unusual vibration detected for ${vibrationVehicle}; verification recommended.`, 'warning');
  }
  updateSafetyStatus();
  showToast(result.classList.contains('warning-result') ? 'Vibration event simulated.' : 'Vibration event cleared.');
});

byId('triggerImpact').addEventListener('click', () => {
  if (impactPending) return;
  impactPending = true;
  byId('accidentResult').className = 'module-result warning-result';
  byId('accidentResult').textContent = 'Possible impact detected near Zone B. Confirm or dismiss this demo alert.';
  byId('impactActions').hidden = false;
  addActivity('Possible vehicle impact simulated near Zone B; awaiting confirmation.', 'warning');
  updateSafetyStatus();
  showToast('Possible impact: please confirm or dismiss.');
});

byId('confirmSos').addEventListener('click', () => {
  const contact = byId('emergencyContact').value.trim();
  if (!contact) {
    byId('emergencyContact').focus();
    byId('accidentResult').textContent = 'Enter a demo contact before confirming the simulated SOS.';
    return;
  }
  impactPending = false;
  byId('impactActions').hidden = true;
  byId('accidentResult').className = 'module-result alert-result';
  byId('accidentResult').textContent = `Demo SOS confirmed for ${contact}. No message was sent. Location: Parking Zone B (simulated).`;
  addActivity(`Demo SOS confirmed for ${contact}; simulated location: Parking Zone B. No message sent.`, 'alert');
  updateSafetyStatus();
  showToast('Demo SOS confirmed. No contact was reached.');
});

byId('dismissImpact').addEventListener('click', () => {
  impactPending = false;
  byId('impactActions').hidden = true;
  byId('accidentResult').className = 'module-result safe-result';
  byId('accidentResult').textContent = 'Impact alert dismissed as a false alarm.';
  addActivity('Possible impact alert dismissed as a false alarm.', 'normal');
  updateSafetyStatus();
  showToast('Impact alert dismissed.');
});

byId('clearActivity').addEventListener('click', () => {
  byId('activityList').replaceChildren();
  const empty = document.createElement('div');
  empty.className = 'activity-empty';
  empty.textContent = 'No events yet. Try one of the safety simulations above.';
  byId('activityList').append(empty);
});

document.querySelectorAll('.side-nav a').forEach((link) => {
  link.addEventListener('click', () => {
    document.querySelectorAll('.side-nav a').forEach((item) => item.classList.remove('active'));
    link.classList.add('active');
  });
});

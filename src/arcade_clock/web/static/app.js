"use strict";
const $ = (id) => document.getElementById(id);
const descriptions = {pong:"The original court classic",breakout:"One more brick. One more minute.",platformer:"A tiny knight. A grand adventure.",asteroids:"A little space between seconds",maze_muncher:"Chasing dots around the clock",gladius:"Time flies. So do you.",invaders:"Earth has a new timekeeper",frogger:"Just one more lily pad",bubble_bloom:"A little dragon. A garden of bubbles.",landscape:"Your weather. Four seasons. A living landscape."};
let state, token, dirty = false, busy = false, online = false, noticeTimer;
let framePending = false;
let lastRotationMinutes = 5;
let weatherLocation, locationResults = [], searchingLocation = false;

async function api(path, method = "GET", body) {
  const response = await fetch(path, {method, headers: body === undefined ? {} : {"Content-Type":"application/json","X-Arcade-Token":token}, body: body === undefined ? undefined : JSON.stringify(body), signal:AbortSignal.timeout(8000)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "The clock could not complete that request.");
  return result;
}
function notify(message, error = false) {
  clearTimeout(noticeTimer);
  $("notice").textContent = message;
  $("notice").dataset.error = String(error);
  $("notice").hidden = false;
  noticeTimer = setTimeout(() => { $("notice").hidden = true; }, error ? 12000 : 5500);
}
function connection(connected) {
  online = connected;
  $("connection").dataset.state = connected ? "online" : "offline";
  $("connection-text").textContent = connected ? "CONNECTED" : "OFFLINE";
  $("controls").disabled = !connected || busy;
  if (!connected) $("preview-led").dataset.state = "offline";
  buttons();
}
function buttons() {
  $("save-button").disabled = !dirty || busy || !online;
  $("reset-button").disabled = !dirty || busy || !online;
  $("landscape-test-button").disabled = busy || !online || Boolean(state?.pending);
  $("save-title").textContent = dirty ? "A NEW HIGH SCORE IN THE MAKING." : state?.error ? "SOMETHING NEEDS ATTENTION." : state?.pending ? "GETTING YOUR CLOCK READY…" : "ALL SET. LET’S PLAY.";
  $("save-description").textContent = dirty ? "You have unsaved changes." : state?.error || (state?.pending ? "Saved on your clock. Waiting for the display to apply it." : "Your settings are saved on your clock.");
}
function setDirty() { dirty = true; updateRoster(); nightControls(); buttons(); }
function selectedGames() { return [...document.querySelectorAll(".roster-check:checked")].map(input => input.value); }
function updateRoster() {
  const games = selectedGames();
  $("game-count").textContent = `${games.length} OF ${state?.games.length || 0} FACES SELECTED`;
  const select = $("default-game");
  const chosen = select.value || state?.settings.default_game;
  select.replaceChildren(new Option("Surprise me at startup", "random"));
  for (const game of state?.games || []) if (games.includes(game.id)) select.add(new Option(game.title, game.id));
  select.value = chosen;
  if (!select.value) select.value = games[0] || "random";
  for (const button of document.querySelectorAll(".start-button")) {
    const saved = state?.settings.games.includes(button.dataset.game);
    const only = button.classList.contains("only-button");
    button.disabled = (!only && !saved) || busy;
    button.title = only ? "Make this the startup face, turn rotation off and start it now" : saved ? "Switch your clock to this face immediately" : "Enable this face and save settings first";
  }
  rotationControls();
}
function rotationControls() {
  const enabled = $("rotation-enabled").checked;
  $("rotation-minutes").disabled = !enabled;
  $("rotation-minutes").required = enabled;
  $("rotation-warning").hidden = !enabled || selectedGames().length >= 2;
}
function populateRotation(minutes) {
  if (minutes > 0) lastRotationMinutes = minutes;
  $("rotation-enabled").checked = minutes > 0;
  $("rotation-minutes").value = lastRotationMinutes;
  rotationControls();
}
function nightControls() {
  const enabled = $("night-enabled").checked;
  $("night-fields").dataset.disabled = String(!enabled);
  for (const id of ["night-start","night-end","night-mode","night-brightness"]) $(id).disabled = !enabled;
  $("night-start").required = enabled; $("night-end").required = enabled;
  $("night-brightness-wrap").hidden = $("night-mode").value !== "dim";
}
function populate(settings) {
  weatherLocation = {name:settings.weather_location,latitude:settings.weather_latitude,longitude:settings.weather_longitude,timezone:settings.weather_timezone};
  $("weather-search").value = weatherLocation.name;
  showLocation();
  locationResults = [];
  $("weather-location-results").hidden = true;
  $("weather-results-label").hidden = true;
  $("landscape-clock-style").value = settings.landscape_clock_style;
  $("landscape-season").value = settings.landscape_season;
  $("landscape-theme").value = settings.landscape_theme;
  $("landscape-show-ping").checked = settings.landscape_show_ping ?? true;
  $("ping-target").value = settings.ping_target;
  $("timezone").value = settings.timezone;
  $("hour-format").value = String(settings.hour_format ?? 24);
  $("brightness").value = settings.brightness;
  $("brightness-value").value = settings.brightness;
  populateRotation(settings.rotation_minutes);
  $("night-enabled").checked = Boolean(settings.night_start);
  $("night-start").value = settings.night_start || "22:00";
  $("night-end").value = settings.night_end || "07:00";
  $("night-mode").value = settings.night_mode;
  $("night-brightness").value = settings.night_brightness;
  $("night-brightness-value").value = `${settings.night_brightness}%`;
  for (const input of document.querySelectorAll(".roster-check")) input.checked = settings.games.includes(input.value);
  updateRoster(); $("default-game").value = settings.default_game;
  nightControls(); dirty = false; buttons();
}
function createLibrary(games) {
  for (const [index, game] of games.entries()) {
    const article = document.createElement("article"); article.className = "game-card"; article.dataset.game = game.id;
    const top = document.createElement("div"); top.className = "game-top";
    const number = document.createElement("span"); number.className = "game-number"; number.textContent = `FACE ${String(index + 1).padStart(2,"0")}`; top.append(number);
    const label = document.createElement("label"); label.className = "switch";
    const checkbox = document.createElement("input"); checkbox.type = "checkbox"; checkbox.className = "roster-check"; checkbox.value = game.id; checkbox.setAttribute("aria-label", `Include ${game.title} in rotation`);
    const track = document.createElement("span"); track.className = "switch-track"; label.append(checkbox,track); top.append(label);
    const art = document.createElement("div"); art.className = "game-art";
    if (game.art) { const img = document.createElement("img"); img.src = game.art; img.alt = ""; img.width = 64; img.height = 64; img.loading = "lazy"; art.append(img); }
    else { const pixel = document.createElement("span"); pixel.className="fallback-art"; pixel.textContent="▌ · ▐"; art.append(pixel); }
    const details = document.createElement("div"); details.className = "game-details";
    const title = document.createElement("h3"); title.textContent = game.title;
    const description = document.createElement("p"); description.className = "game-description"; description.textContent = descriptions[game.id] || "Your next arcade adventure";
    const start = document.createElement("button"); start.type = "button"; start.className = "start-button"; start.dataset.game = game.id; start.setAttribute("aria-label", `Start ${game.title} now`); start.append(document.createTextNode("START NOW"));
    const arrow = document.createElement("span"); arrow.textContent = "▶"; arrow.setAttribute("aria-hidden","true"); start.append(arrow); start.addEventListener("click", () => startGame(game));
    details.append(title,description,start);
    if (game.id === "landscape") {
      const only = document.createElement("button"); only.type = "button"; only.className = "start-button only-button"; only.dataset.game = game.id;
      only.textContent = "ONLY USE THIS"; only.setAttribute("aria-label", `Only use ${game.title}`);
      only.addEventListener("click", () => onlyUse(game));
      const hint = document.createElement("p"); hint.className = "hint"; hint.textContent = "Make this your startup face and turn rotation off.";
      details.append(only,hint);
    }
    article.append(top,art,details); $("game-grid").append(article);
  }
}
function showState(next) {
  const previousRevision = state?.revision;
  const previousError = state?.error;
  state = next;
  if (next.token) token = next.token;
  if (!$("game-grid").children.length) {
    createLibrary(next.games);
    $("landscape-theme").replaceChildren(...next.landscape_themes.map(theme => new Option(theme.title, theme.id)));
    populate(next.settings);
  }
  else if (!dirty && previousRevision !== next.revision) populate(next.settings);
  const game = next.games.find(game => game.id === next.current_game);
  const test = next.landscape_test;
  $("now-playing").textContent = test?.active ? "WEATHER · 24H TEST" : next.sleeping ? "TAKING A PIXEL NAP" : game?.title || "STARTING UP…";
  $("rotation-status").textContent = test?.active ? "TEST IN PROGRESS" : next.settings.rotation_minutes ? (next.settings.games.length < 2 ? "SELECT 2+ FACES" : `EVERY ${next.settings.rotation_minutes} MIN`) : "OFF · ONE FACE";
  $("landscape-test-button").textContent = test?.active ? "STOP TEST ■" : "TEST 24 HOURS ▶";
  $("landscape-test-running").hidden = !test?.active;
  $("landscape-test-frame").hidden = !test?.active;
  if (test?.active) {
    $("landscape-test-status").textContent = `${test.time} · ${test.location} · ${test.remaining_s}s remaining`;
    $("landscape-test-progress").value = test.progress;
  }
  $("version").textContent = `V${next.version}`;
  [...document.querySelectorAll(".game-card")].forEach((card,index) => {
    const playing = card.dataset.game === next.current_game && !next.sleeping;
    card.dataset.playing = String(playing);
    const number = card.querySelector(".game-number"); number.textContent = playing ? "● NOW PLAYING" : `FACE ${String(index+1).padStart(2,"0")}`; number.classList.toggle("playing-label",playing);
  });
  if (next.error && next.error !== previousError) notify(next.error,true);
  updateRoster(); buttons();
}
async function refresh() {
  try { showState(await api("/api/state")); connection(true); refreshFrame(); }
  catch { connection(false); if (!state) { $("save-title").textContent="WAITING FOR YOUR CLOCK."; $("save-description").textContent="The panel will reconnect automatically."; } }
}
function refreshFrame() {
  if (framePending || document.hidden) return;
  framePending = true;
  const image = $("live-frame");
  image.onload = () => {
    framePending=false;image.hidden=false;$("frame-placeholder").hidden=true;$("preview-led").dataset.state="online";
    if (state?.landscape_test?.active) $("landscape-test-frame").src = image.src;
  };
  image.onerror = () => {framePending=false;$("preview-led").dataset.state="offline";};
  image.src = `/api/frame.png?t=${Date.now()}`;
}
async function startGame(game) {
  busy=true; connection(online);
  try { await api("/api/start","POST",{game:game.id}); notify(`Starting ${game.title} on your clock…`); await refresh(); }
  catch(error) { notify(error.message,true); }
  finally {busy=false;connection(online);updateRoster();}
}
async function onlyUse(game) {
  if (busy || !online) return;
  busy=true; connection(online);
  try {
    const next = {...state, ...await api("/api/only", "POST", {game:game.id})};
    showState(next);
    // Apply this action's three fields while keeping unrelated draft edits.
    for (const input of document.querySelectorAll(".roster-check")) input.checked = next.settings.games.includes(input.value);
    updateRoster();
    $("default-game").value = next.settings.default_game;
    populateRotation(next.settings.rotation_minutes);
    dirty = Object.entries(formSettings()).some(([key,value]) => JSON.stringify(value) !== JSON.stringify(next.settings[key]));
    buttons();
    notify(`Only ${game.title} will be used. Rotation is off.${dirty ? " Your other edits are still unsaved." : ""}`);
    await refresh();
  } catch(error) {notify(error.message,true);}
  finally {busy=false;connection(online);updateRoster();}
}
$("landscape-test-button").addEventListener("click", async () => {
  if (busy || !online || state?.pending) return;
  const active = !state?.landscape_test?.active;
  busy = true; connection(online);
  try {
    showState({...state, ...await api("/api/landscape-test", "POST", {active})});
    notify(active ? "Starting a 60-second tour of today. Your saved settings will be used." : "Stopping the test and returning to your live clock…");
    await refresh();
  } catch (error) { notify(error.message, true); }
  finally { busy = false; connection(online); updateRoster(); }
});
$("controls-form").addEventListener("input", event => {
  if (event.target.id === "weather-search") return;
  if (event.target.id === "rotation-minutes" && event.target.validity.valid) {
    lastRotationMinutes = Number(event.target.value);
  }
  if (event.target.id === "rotation-enabled") {
    rotationControls();
    if (event.target.checked && !$("rotation-minutes").validity.valid) {
      $("rotation-minutes").value = lastRotationMinutes;
    }
  }
  $("brightness-value").value = $("brightness").value;
  $("night-brightness-value").value = `${$("night-brightness").value}%`;
  setDirty();
});
$("reset-button").addEventListener("click", () => populate(state.settings));
function formSettings() {
  const games = selectedGames();
  const night = $("night-enabled").checked;
  const settings = {timezone:$("timezone").value.trim(),hour_format:Number($("hour-format").value),brightness:Number($("brightness").value),default_game:$("default-game").value,games,rotation_minutes:$("rotation-enabled").checked?Number($("rotation-minutes").value):0,night_start:night?$("night-start").value:"",night_end:night?$("night-end").value:"",night_mode:$("night-mode").value,night_brightness:Number($("night-brightness").value)};
  Object.assign(settings, {weather_location:weatherLocation.name,weather_latitude:weatherLocation.latitude,weather_longitude:weatherLocation.longitude,weather_timezone:weatherLocation.timezone,landscape_clock_style:$("landscape-clock-style").value,landscape_season:$("landscape-season").value,landscape_theme:$("landscape-theme").value,landscape_show_ping:$("landscape-show-ping").checked,ping_target:$("ping-target").value.trim()});
  return settings;
}
$("controls-form").addEventListener("submit", async event => {
  event.preventDefault();
  const games = selectedGames();
  if (!games.length) { notify("Keep at least one clock face in your lineup.",true); return; }
  if ($("rotation-enabled").checked && games.length < 2) { notify("Select at least two faces to enable rotation.",true); return; }
  const night = $("night-enabled").checked;
  if (night && $("night-start").value === $("night-end").value) {notify("Choose different start and end times for the night schedule.",true);return;}
  const settings = formSettings();
  busy=true;connection(online);
  try {await api("/api/settings","PUT",settings);dirty=false;notify("Settings saved. Your clock is getting ready…");await refresh();}
  catch(error) {notify(error.message,true);}
  finally {busy=false;connection(online);updateRoster();nightControls();}
});
function showLocation() {
  $("weather-selected-location").textContent = `Selected: ${weatherLocation.name} · ${weatherLocation.timezone}`;
}
async function findLocation() {
  const query = $("weather-search").value.trim();
  if (query.length < 2) {notify("Enter at least two characters to find a city.",true);return;}
  if (searchingLocation || !online) return;
  searchingLocation = true;
  $("weather-search-button").disabled = true;
  $("weather-search-button").textContent = "Searching…";
  try {
    const result = await api(`/api/locations?q=${encodeURIComponent(query)}`);
    if ($("weather-search").value.trim() !== query) return;
    locationResults = result.locations;
    const select = $("weather-location-results");
    select.replaceChildren(new Option(locationResults.length ? "Choose a location…" : "No locations found", ""));
    locationResults.forEach((location,index) => select.add(new Option(`${location.name} · ${location.timezone}`,String(index))));
    select.hidden = false;
    $("weather-results-label").hidden = false;
  } catch (error) {notify(error.message,true);}
  finally {searchingLocation=false;$("weather-search-button").disabled=false;$("weather-search-button").textContent="Find city";}
}
$("weather-search-button").addEventListener("click", findLocation);
$("weather-search").addEventListener("keydown", event => {if(event.key === "Enter"){event.preventDefault();findLocation();}});
$("weather-location-results").addEventListener("change", event => {
  if (event.target.value === "") return;
  const location = locationResults[Number(event.target.value)];
  if (!location) return;
  weatherLocation = location;
  $("weather-search").value = location.name;
  showLocation();setDirty();
});
window.addEventListener("beforeunload",event => {if(dirty){event.preventDefault();event.returnValue="";}});
async function loadTimezones() {
  try { const zones = await api("/api/timezones"); $("timezones").replaceChildren(...zones.map(zone => new Option(zone,zone))); }
  catch { /* A typed IANA timezone still works; try again after reconnect. */ }
}
async function poll() {
  if (!document.hidden) await refresh();
  setTimeout(poll, state?.landscape_test?.active ? 500 : 2000);
}
poll(); loadTimezones();
document.addEventListener("visibilitychange",() => {if(!document.hidden) refresh();});

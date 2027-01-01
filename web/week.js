/* The Week tab: green or red, 1 to 7 days out. index.html calls WEEK.paint with status.json and its own helpers.
 *
 * Rules it keeps:
 *  - Every number comes from status.week (backend/waddell/week.py). Missing or old data is said, never filled in.
 *  - The scores shown are from seasons the model had not seen, and they travel with the forecast.
 *  - It never changes today's or tomorrow's call. After sunset tomorrow's card repeats the evening call.
 */
const WEEK = (() => {
  /* What "lines up" means. Starting numbers from the owner's notes (2027-01-01), meant to change after real riding days.
     chance: lowest chance of a green day; surf: middle of the surf estimate, ft; tide: height while rising, ft;
     from: start of the windy hours, which end at sunset or 7 PM; need: hours of that tide; big: experts only, the site's own line. */
  const LINE = {chance:70, surf:[3, 5], tide:[2.5, 4.5], from:12, need:2, big:6}, GREEN = 50, OLD_H = 36, DEAD_H = 72;
  const day = (d, o) => new Date(d + "T12:00:00Z").toLocaleDateString("en-US", {timeZone:"UTC", ...o});
  const wd = d => day(d, {weekday:"short"}), md = d => day(d, {month:"short", day:"numeric"}), full = d => day(d, {weekday:"long", month:"short", day:"numeric"});
  const gap = (a, b) => Math.round((new Date(b) - new Date(a)) / 864e5), days = n => `${n} day${n === 1 ? "" : "s"}`, has = v => v != null;
  const cls = p => p >= 70 ? "g2" : p >= GREEN ? "g1" : p > 30 ? "r1" : "r2", word = p => ({g2:"Green", g1:"Leaning green", r1:"Leaning red", r2:"Red"})[cls(p)];
  const hr = h => { const m = Math.round(h * 60), H = Math.floor(m / 60) % 24; return `${H % 12 || 12}${m % 60 ? ":" + String(m % 60).padStart(2, "0") : ""} ${H < 12 ? "AM" : "PM"}`; };
  const span = (a, b) => `${a < 12 === b < 12 ? hr(a).replace(/ [AP]M/, "") : hr(a)}–${hr(b)}`;
  let H, T, D;      // the page's helpers, status.week, and the days still ahead

  /* turns of the tide on one day, and the stretch of windy hours with a rising tide in range */
  function tide(d) {
    const x = H.tides(d), end = Math.min(19, H.sunset); let from = null, to = null;
    for (let h = LINE.from; h <= end; h += .25) { const t = H.tideAt(x, h); if (t && t.up && t.ft >= LINE.tide[0] && t.ft <= LINE.tide[1]) { from ??= h; to = h; } }
    return {turns:x.filter(p => p.h >= 10 && p.h < 20), from, to, ok:from != null && to - from >= LINE.need};
  }
  function lines(r) {
    const t = tide(r.date), out = {t};
    if (!r.surf_ft) return out;
    const mid = (r.surf_ft[0] + r.surf_ft[1]) / 2, surf = mid >= LINE.surf[0] && mid <= LINE.surf[1];
    if (mid >= LINE.big) return {...out, k:"bigs", say:"Big surf, experts only"};
    if (r.p < GREEN || !t.turns.length) return out;
    if (surf && t.ok) return r.p >= LINE.chance ? {...out, k:"star", say:`★ Lines up ${span(t.from, t.to)}`} : {...out, k:"may", say:"Lines up if the wind comes"};
    const low = t.turns.find(x => !x.hi && x.h >= LINE.from);
    return {...out, k:"ok", say:`Still good. Not perfect: ${[surf ? "" : mid < LINE.surf[0] ? "smaller surf" : "bigger surf", t.ok ? "" : low ? `low tide ${hr(Math.round(low.h * 2) / 2)}` : "tide is off"].filter(Boolean).join(", ")}`};
  }
  const lead = d => gap(T.run.slice(0, 10), d);                                  // days after the forecast run
  const score = (d, what) => { const k = lead(d.date), s = T.trust[d.season]; return s && s[what] && k >= 1 ? s[what][k - 1] : null; };
  const guess = m => D.map(d => d.date).find(d => m[d] >= GREEN);

  function hero() {
    const winter = D[0].season === "winter", tc = [...T.past.map(r => r.chances), Object.fromEntries(T.days.map(d => [d.date, d.chance_pct]))].reverse().map(c => c[H.today]).find(has);
    const on = D.findIndex(d => d.p >= GREEN), off = D.findIndex(d => d.p < GREEN), top = D.reduce((a, b) => b.p > a.p ? b : a), n = D.length;
    const date = d => `${wd(d)} ${+d.slice(8)}`, out = i => i === 0 ? "Tomorrow" : `${i + 1} days out`;
    let eye, big, line, note, pic, small = "";
    if (on < 0) {
      eye = "Next green day"; big = "None in sight yet"; small = " s"; pic = "off"; line = `Best chance so far is ${wd(top.date)}, at ${top.p}%`;
      const c = T.trust[D[0].season] && T.trust[D[0].season].good_caught[2];
      note = winter ? `Winter version, still being tested. It is cautious: 3 days ahead it called only ${c}% of the good winter days green, so check back daily.` : "Check back daily. In past droughts that looked like this, the wind still came back within the week about half the time.";
    } else if (off === 0 || on === 0 && has(tc) && tc < GREEN) {
      const d = D[on], g = score(d, "green_right");
      eye = "Best guess for the next green day"; big = date(d.date); pic = on < 2 ? "rig" : "watch"; line = `${out(on)}, ${d.p}% chance it's green`;
      note = d.p < 70 ? "Only leaning green, so it could still flip. It updates daily." : has(g) ? `In past ${d.season === "winter" ? "winters" : "seasons"}, a green call this far out came good ${g}% of the time. It updates daily and will keep moving.` : "It updates daily and will keep moving.";
    } else if (off > 0) {
      const back = D.slice(off).find(d => d.p >= GREEN);
      eye = "Best guess for the last green day"; big = date(D[off - 1].date); pic = "on"; line = `${wd(D[off].date)} is the first red day, ${D[off].p}% chance of green`;
      note = back ? `The next green day after that looks like ${full(back.date)}, at ${back.p}%.` : "No green day after that in this forecast yet.";
    } else { const low = D.reduce((a, b) => b.p < a.p ? b : a); eye = `The next ${days(n)}`; big = "Green all week"; small = " s"; pic = "on"; line = `The weakest day is ${wd(low.date)}, at ${low.p}%`; note = "It updates daily as new forecasts arrive."; }
    const before = T.past.length ? T.past[T.past.length - 1].chances : null, a = before && guess(before), b = D.find(d => d.p >= GREEN), mv = a && b ? gap(a, b.date) : null;
    const moved = !before ? ["–", "First forecast"] : mv === 0 ? ["Same day", "As the day before"] : mv ? [days(Math.abs(mv)), `${mv > 0 ? "Later" : "Sooner"} than the day before`] : b ? ["New", "None the day before"] : a ? ["Dropped", `Was ${wd(a)} the day before`] : ["No change", "None the day before either"];
    const green = D.filter(d => d.p >= GREEN), row = [["Green days ahead", `${green.length} of ${n}`, `${green.filter(d => d.p >= 70).length} likely, ${green.filter(d => d.p < 70).length} leaning`], ["Best chance", wd(top.date), `${top.p}% green`], ["Next green guess", ...moved], ["Updated", H.timeOf(T.made).replace(/:\d\d/, ""), "Once a day, after midday"]];
    return `<section class="hero lt" aria-label="Best guess"><div class="art">${H.scene(pic)}</div><div class="say"><div class="eye">${eye}</div><p class="big${small}">${big}</p><p class="line">${line}</p><p class="nt">${note}</p></div><div class="cond c4">${row.map(([a, b, c], i) => `<div>${i ? H.TRI : ""}<div class="lab">${a}</div><b>${b}</b><span>${c}</span></div>`).join("")}</div></section>`;
  }

  function cards() {
    const L = D.map(lines), pick = D.findIndex(d => d.p >= GREEN), turn = x => `${x.hi ? "High" : "Low"} ${hr(Math.round(x.h * 4) / 4)}`, key = [["g2", "Green, 70%+"], ["g1", "Leaning green"], ["r1", "Leaning red"], ["r2", "Red, 30% or less"]];
    const a = D.map((d, i) => {
      const l = L[i], [lo, hi] = d.wind_mph, south = d.wind_deg >= 100 && d.wind_deg <= 260 && (lo + hi) / 2 >= H.ride;
      const row = [["Wind", `${H.sp(lo)}–${H.sp(hi)} ${H.u()} ${H.pt(d.wind_deg)}`], ["Surf", d.surf_ft ? `${d.surf_ft[0]}–${d.surf_ft[1]} ft` : "–"], ["Swell", d.surf_ft ? `${Math.round(d.swell_ft)} ft, ${d.swell_s} s ${H.pt(d.swell_deg)}` : "–"], ["Tide", l.t.turns.map(turn).join("<br>") || "–"]];
      return `<article class="${i === pick ? "pick" : ""}"><div class="cap ${cls(d.p)}"><b>${wd(d.date)}</b><span>${md(d.date)}</span><br><span>${word(d.p)}</span></div><div class="in2"><div class="pc">${d.p}%<small>chance green</small></div><dl>${row.map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join("")}</dl></div><div class="ft2">${south ? `<div class="say2">South storm wind, experts only</div>` : ""}${l.k ? `<div class="lu ${l.k}">${l.say}</div>` : ""}${d.evening ? `<div class="lu ok">From tonight's Tomorrow call</div>` : ""}</div></article>`;
    }).join("");
    const st = D.filter((_, i) => L[i].k === "star").map(d => wd(d.date));
    return `<section class="panel"><div class="ph"><h2>${H.TRI}The next ${days(D.length)}</h2><div class="key">${key.map(([c, t]) => `<span><i class="${c}"></i>${t}</span>`).join("")}</div></div><div class="wk" style="--n:${D.length}">${a}</div>
      <p class="soon"><b>${st.length ? `★ Wind, surf and tide line up on ${st.join(", ").replace(/, (?=\w+$)/, " and ")}.` : "No day fully lines up this week."}</b> The star goes to a likely green day with about ${LINE.surf.join("–")} ft surf and a rising ${LINE.tide.join("–")} ft tide for ${LINE.need} or more of the windy hours. Any green day with some swell can still be good. These are starting numbers, to be tuned on real riding days.</p></section>`;
  }

  /* one row per day's forecast, one column per date: read down a column to see one day settle */
  function grid() {
    const rows = [...T.past, {run:T.run.slice(0, 10), chances:Object.fromEntries(T.days.map(d => [d.date, d.chance_pct]))}].slice(H.narrow ? -5 : -6);
    if (rows.length < 2) return "";
    const a = H.shiftDay(rows[0].run, 1), n = gap(a, T.days[T.days.length - 1].date) + 1, C = Array.from({length:n}, (_, i) => H.shiftDay(a, i));
    let boxed = false, h = `<span>${H.narrow ? "From" : "Forecast"}</span>` + C.map(d => `<span class="hd">${H.narrow ? wd(d)[0] : wd(d)}<br>${+d.slice(8)}</span>`).join("");
    for (const r of rows) {
      const k = C.filter(d => has(r.chances[d])), g = r.chances[k[0]] < GREEN && k.find(d => r.chances[d] >= GREEN); boxed ||= !!g;
      h += `<span>${H.narrow ? `${+r.run.slice(5, 7)}/${+r.run.slice(8)}` : `${wd(r.run)} ${md(r.run)}`}</span>` + C.map(d => { const p = r.chances[d]; return has(p) ? `<b class="${cls(p)}${d === g ? " nm" : ""}" title="${md(d)}: ${p}%">${p}</b>` : "<span></span>"; }).join("");
    }
    return `<section class="panel"><div class="ph"><h2>${H.TRI}How the week has firmed up</h2></div><div class="gr" style="grid-template-columns:${H.narrow ? 46 : 104}px repeat(${n},minmax(0,1fr))">${h}</div><p class="sm">Each row is one day's forecast, with the chance of green for each date. Read down a column to see one day settle.${boxed ? " The outlined box is that day's best guess for the next green day." : ""}</p></section>`;
  }

  function engine() {
    const need = T.needs.offshore_nw_mph, pull = T.needs.pressure_mb, o = D.map(d => d.offshore_nw_mph), s0 = v => Math.max(0, v), N = H.sp(need), U = H.u(), k = o.findIndex(v => v >= need), best = o.indexOf(Math.max(...o)), drop = o.findIndex(v => v < need);
    let t = `${D[0].season === "winter" ? "In winter, about half the days are good once the NW wind offshore reaches" : "Green days usually need about"} ${N} ${U}${D[0].season === "winter" ? "" : " of NW wind offshore"}. `;
    t += k < 0 ? `The closest it gets is ${H.sp(s0(o[best]))} on ${wd(D[best].date)}.` : k === 0 ? drop > 0 ? `Tomorrow has ${H.sp(o[0])}, and it falls below that on ${wd(D[drop].date)}.` : "It stays above that all week." : `Tomorrow has ${H.sp(s0(o[0]))}, and it is forecast to pass ${N} on ${wd(D[k].date)}.`;
    const odd = D.find(d => d.offshore_nw_mph >= need && d.p < GREEN);
    if (odd) t += ` ${wd(odd.date)} has enough wind offshore, but the other signs still point to red at the beach.`;
    const bars = (v, need, max, show, lab) => `<div class="bars" style="--n:${v.length}">${v.map(x => `<div><i class="${need != null && x >= need ? "y" : ""}" style="height:${Math.max(1, Math.min(1, s0(x) / max) * 100)}%"></i></div>`).join("")}${need != null ? `<u style="bottom:${need / max * 100}%"><em>${lab}</em></u>` : ""}</div><div class="dn" style="--n:${v.length}">${v.map((x, i) => `<span><b>${show(x)}</b>${wd(D[i].date)}</span>`).join("")}</div>`;
    return `<section class="panel"><div class="ph"><h2>${H.TRI}What the wind is waiting for</h2></div><p class="lead">${t}</p><div class="eng"><div><h3>NW wind offshore, ${U}</h3><p>Forecast just off Waddell. The strongest single clue.</p>${bars(o, need, Math.max(30, ...o) * 1.05, x => H.sp(s0(x)), `about ${N} needed`)}</div>
     <div><h3>Pressure pull inland, mb</h3><p>San Francisco minus Sacramento. Second best clue.</p>${bars(D.map(d => d.pressure_mb), pull, Math.max(3.6, ...D.map(d => d.pressure_mb)) * 1.05, x => x.toFixed(1).replace("-", "−"), `about ${pull} needed`)}</div>
     <div class="heat"><h3>Inland heat, Sacramento high</h3><p>For reference only. In past seasons heat alone barely told green days from red ones.</p><div class="dn" style="--n:${D.length};margin-top:8px">${D.map(d => `<span><b>${d.inland_f}°</b>${wd(d.date)}</span>`).join("")}</div></div></div></section>`;
  }

  function trust() {
    const acc = a => `<div class="acc">${a.map((v, i) => `<div><b>${has(v) ? v + "%" : "–"}</b>day ${i + 1}</div>`).join("")}</div>`, both = Object.keys(T.trust).length > 1;
    const one = (s, t) => s === "summer"
      ? `${both ? "<h3>April to September days</h3>" : ""}<p>Share of days called right, green or red, by how many days ahead. Tested on April to September ${t.first} to ${t.last}, each season on a model that had not seen it.</p>${acc(t.right)}<p class="sm">When a drought of 5 or more red days was about to end, the exact day was right 78% of the time the day before, 62% two days before and 50% three days before.</p>`
      : `${both ? "<h3>October to March days</h3>" : ""}<p>This is the winter version, still being tested. A good winter day is clearing wind from the northwest without big gusts, which is only about ${t.good_usual}% of days. When it called one green, this is how often it came good, by days ahead, in past winters.</p>${acc(t.green_right)}<h3>Share of the good days it called green</h3>${acc(t.good_caught)}<p class="sm">It misses many good winter days, more the further out they are. Days shown at 30 to 49% came good ${t.maybe_good}% of the time, so they are worth a second look. Each winter was tested on a model that had not seen it.</p>`;
    return `<section class="panel tr2"><div class="ph"><h2>${H.TRI}How far to trust it</h2></div>${Object.entries(T.trust).map(([s, t]) => one(s, t)).join("")}</section>`;
  }

  function paint(el, s, helpers) {
    H = helpers; T = s.week;
    const age = T && T.made ? H.ageMin(T.made) / 60 : Infinity;
    D = (T && T.days || []).filter(d => d.date > H.today && has(d.chance_pct) && d.wind_mph).map(d => { const e = H.evening && H.evening.date === d.date; return {...d, p:e ? H.evening.chance : d.chance_pct, evening:e}; });
    if (!D.length || age > DEAD_H) { el.innerHTML = `<section class="panel"><h2>${H.TRI}No week-ahead forecast right now</h2><p class="wkn">${T ? `The last one was made ${H.ago(T.made)}, too old to use.` : "It has not arrived."} Today and Tomorrow do not depend on it.</p></section>`; return; }
    const part = f => { try { return f(); } catch (e) { console.error("Week section failed:", f.name, e); return ""; } };
    el.innerHTML = `${age > OLD_H ? `<p class="wkn">This forecast was made ${H.ago(T.made)}. Today's has not arrived yet.</p>` : ""}${[hero, cards, grid, engine, trust].map(part).join("")}
      <p class="sm wkf">Swell is the offshore forecast near Waddell. Surf is a rough size at the beach worked out from it, not yet checked against the beach. Tides are for Santa Cruz. Wind is the speed expected to hold for 2 hours, a rough guide this far out. Worked out from NOAA and ECMWF forecasts (ECMWF open data, CC BY 4.0).</p>`;
  }
  return {paint, LINE};
})();

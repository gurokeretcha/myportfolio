/* Gurami Keretchashvili: site scripts. No dependencies.

   1. Next token: a small, hand-written language model that writes the
      introduction in the header. Each word's weight is the model's
      confidence in it; underlined words had alternatives.
   2. Training run: the career timeline drawn as a loss curve, with every
      role on the same time axis.
   3. Contact: open the visitor's message in their email app. */

(() => {
	'use strict';

	const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
	const $ = (selector, root = document) => root.querySelector(selector);
	const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
	const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

	/* ==================================================================
	 * 1. Next token
	 * ================================================================== */

	// Words the model is nearly always sure of.
	const FUNCTION_WORDS = new Set([
		'a', 'an', 'the', 'of', 'for', 'to', 'in', 'at', 'and', 'that', 'its', 'his',
		'their', 'which', 'who', 'on', 'with', 'from', 'one', 'every', 'both', 'into',
		'than', 'more', 'then', 'got', 'had', 'has', 'whose',
	]);

	// A stable, made-up confidence (a logit against "anything else") for a word
	// that has no alternatives in the tree.
	function confidence(word) {
		const bare = word.replace(/[^\p{L}\p{N}]/gu, '').toLowerCase();
		if (FUNCTION_WORDS.has(bare)) return 4.4;
		let h = 7;
		for (const ch of word) h = (h * 31 + ch.codePointAt(0)) >>> 0;
		const jitter = (h % 1000) / 1000;
		return (/^[\p{Lu}\d]/u.test(word) ? 1.9 : 2.5) + jitter * 1.4;
	}

	// Tiny DSL for the story tree.
	//   S(...parts)   a sequence; strings become one token per word
	//   B([...])      a branch: the model chooses one option here
	//   O(t, l, ...)  an option with text t and logit l. Anything after it is
	//                 that option's own continuation; afterwards the sentence
	//                 carries on with whatever followed the branch.
	//   { go }        where the "read more" link points once this option is used
	const S = (...parts) => parts.flatMap((p) => (typeof p === 'string'
		? p.split(/\s+/).filter(Boolean).map((w) => ({ w, c: confidence(w) }))
		: [p]));
	const B = (options) => ({ b: options });
	const O = (t, l, ...rest) => {
		const go = rest[0] && rest[0].go ? rest.shift().go : null;
		return { t, l, go, seq: rest.length ? S(...rest) : null };
	};

	// Every sentence this can produce is true.
	const STORY = S(B([
		O('turns', 2.4, { go: 'role:mistral' },
			'Mistral AI’s models into', B([O('working', 1.3), O('real', 0.9), O('useful', 0.6)]), 'products for its customers.'),
		O('led', 1.3, { go: 'role:slb' },
			'an eleven-person deep learning team at SLB,', B([
				O('shipping', 1.2, 'models that read borehole images and sonic logs.'),
				O('publishing', 0.8, { go: '#research' }, 'papers at SPWLA and contributing to patents.'),
				O('mentoring', 0.5, 'interns whose research became published papers.'),
			])),
		O('is', 1.0, B([
			O('an', 1.6, { go: 'role:mistral' }, 'applied AI engineer at Mistral AI in Paris.'),
			O('named', 0.9, { go: '#research' }, 'on two patents for classifying borehole sonic data.'),
			O('trilingual:', 0.4, { go: '#about' }, 'Georgian, English, and French.'),
		])),
		O('coaches', 0.9, { go: 'role:ioai' },
			'Georgia’s team for the International AI Olympiad, which', B([O('won', 1.2), O('took', 0.8)]), 'bronze in its first year.'),
		O('wrote', 0.6, { go: '#writing' },
			'nine articles for', B([
				O('Towards', 1.4, 'Data Science and Towards AI, from DINOv2 to model deployment.'),
				O('anyone', 0.5, 'who has had to explain a model to their boss.'),
			])),
		O('taught', 0.5, B([
			O('physics', 1.2, { go: 'role:teacher' }, 'and math to more than eighty students in Tbilisi, and every one got into the university they wanted.'),
			O('AI', 0.9, { go: 'role:geolab' }, 'to thirty high school students at GeoLab, in twenty lectures.'),
		])),
		O('won', 0.4, { go: '#honors' }, B([
			O('his', 1.1, 'category at the TBC Datathon and the San Diego Big Data Hackathon, both in 2019.'),
			O('second', 0.7, 'place among 120 teams at the Bank of Georgia Data Challenge.'),
			O('bronze', 0.6, 'at Caucasus University’s logic and math competition, against more than 100 teams.'),
		])),
		O('grew up', 0.3, { go: 'role:school' },
			'in Tbilisi solving olympiad problems, then', B([O('won', 1.1), O('earned', 0.8)]), 'full scholarships to San Diego State and École Polytechnique.'),
	]));

	const ROOT = [{ seq: STORY, i: 0 }];
	const REST_LOGIT = -0.6; // "anything else" at a branch

	const FOLLOW_TEXT = {
		role: 'See this on the timeline',
		'#research': 'See the papers and patents',
		'#writing': 'Read the articles',
		'#honors': 'See the honors',
		'#about': 'Read more about me',
	};

	// Probabilities at temperature T. For a branch: every option plus
	// "anything else". For a plain word: the word against "anything else".
	function probabilities(item, T) {
		if (item.b) {
			const logits = item.b.map((o) => o.l / T);
			const rest = REST_LOGIT / T;
			const m = Math.max(rest, ...logits);
			const ex = logits.map((l) => Math.exp(l - m));
			const er = Math.exp(rest - m);
			const z = ex.reduce((a, b) => a + b, er);
			return { options: ex.map((e) => e / z), rest: er / z };
		}
		const p = 1 / (1 + Math.exp(-item.c / T));
		return { options: [p], rest: 1 - p };
	}

	const weightFor = (p) => Math.round(220 + 560 * Math.pow(p, 0.8));
	const percent = (p) => (p < 0.005 ? '<1%' : `${Math.round(p * 100)}%`);

	// Walk the tree. A stack holds the sequences being read and where we are
	// in each; it is copied, never mutated, so any token can be revisited.
	function advance(stack) {
		const s = stack.slice();
		while (s.length) {
			const top = s[s.length - 1];
			if (top.i < top.seq.length) {
				s[s.length - 1] = { seq: top.seq, i: top.i + 1 };
				return { item: top.seq[top.i], rest: s };
			}
			s.pop();
		}
		return null;
	}

	const enter = (stack, option) => (option.seq ? [...stack, { seq: option.seq, i: 0 }] : stack);

	function pick(item, T, greedy) {
		const logits = item.b.map((o) => o.l);
		const best = Math.max(...logits);
		if (greedy) return logits.indexOf(best);
		const ex = logits.map((l) => Math.exp((l - best) / T));
		let r = Math.random() * ex.reduce((a, b) => a + b, 0);
		for (let i = 0; i < ex.length; i += 1) {
			r -= ex[i];
			if (r <= 0) return i;
		}
		return ex.length - 1;
	}

	function plan(stack, T, greedy) {
		const tokens = [];
		for (;;) {
			const step = advance(stack);
			if (!step) break;
			const { item, rest } = step;
			if (item.b) {
				const choice = pick(item, T, greedy);
				tokens.push({ item, choice, before: rest });
				stack = enter(rest, item.b[choice]);
			} else {
				tokens.push({ item, before: rest });
				stack = rest;
			}
		}
		return tokens;
	}

	const wordOf = (tok) => (tok.item.b ? tok.item.b[tok.choice].t : tok.item.w);
	const sentenceOf = (tokens) => tokens.map(wordOf).join(' ');

	function initModel() {
		const gen = $('#gen');
		const outEl = $('#out');
		const dist = $('#dist');
		const stage = $('#stage');
		const tempInput = $('#temp');
		const tempOut = $('#temp-out');
		const resample = $('#resample');
		const follow = $('#follow');
		if (!gen || !outEl || !dist) return;

		let T = Number(tempInput.value) || 0.8;
		let out = [];
		let run = 0;
		let busy = false;
		let active = null;

		const caret = document.createElement('span');
		caret.className = 'caret';
		caret.setAttribute('aria-hidden', 'true');

		function paint(tok) {
			const { options } = probabilities(tok.item, T);
			const p = options[tok.item.b ? tok.choice : 0];
			tok.el.style.setProperty('--w', weightFor(p));
			if (tok.item.b) {
				tok.el.setAttribute('aria-label', `${wordOf(tok)}, ${percent(p)}. Show alternatives`);
			}
		}

		function makeElement(tok) {
			if (!tok.item.b) {
				const span = document.createElement('span');
				span.className = 'tok';
				span.textContent = tok.item.w;
				return span;
			}
			const button = document.createElement('button');
			button.type = 'button';
			button.className = 'tok tok-b';
			button.textContent = wordOf(tok);
			const show = () => { if (!busy) showPanel(tok); };
			button.addEventListener('mouseenter', show);
			button.addEventListener('focus', show);
			button.addEventListener('click', show);
			return button;
		}

		function append(tok, animate) {
			tok.el = makeElement(tok);
			if (animate) tok.el.classList.add('tok-new');
			const anchor = caret.isConnected ? caret : null;
			if (out.length) outEl.insertBefore(document.createTextNode(' '), anchor);
			outEl.insertBefore(tok.el, anchor);
			out.push(tok);
			paint(tok);
		}

		function truncate(at) {
			out = out.slice(0, at);
			outEl.replaceChildren();
			out.forEach((tok, k) => {
				if (k) outEl.append(' ');
				outEl.append(tok.el);
			});
		}

		/* The distribution panel */

		function showPanel(tok, { thinking = false, anchor = tok.el } = {}) {
			active = tok;
			out.forEach((t) => t.el.classList.toggle('is-active', t === tok));

			const order = tok.item.b.map((_, i) => i).sort((a, b) => tok.item.b[b].l - tok.item.b[a].l);
			const rows = order.map((i) => {
				const row = document.createElement('button');
				row.type = 'button';
				row.className = 'dist-row';
				row.dataset.i = String(i);
				if (!thinking && i === tok.choice) row.classList.add('is-chosen');
				row.innerHTML = '<span class="dist-word"></span><span class="dist-bar"><i></i></span><span class="dist-pct"></span>';
				row.firstChild.textContent = tok.item.b[i].t;
				row.addEventListener('click', () => choose(tok, i));
				return row;
			});
			const other = document.createElement('div');
			other.className = 'dist-row dist-other';
			other.dataset.i = 'rest';
			other.innerHTML = '<span class="dist-word">anything else</span><span class="dist-bar"><i></i></span><span class="dist-pct"></span>';
			dist.replaceChildren(...rows, other);
			dist.hidden = false;

			updatePanel(thinking);
			place(anchor);

			if (thinking && !reduceMotion.matches) {
				// Grow the bars from zero so the decision is visible.
				requestAnimationFrame(() => requestAnimationFrame(() => updatePanel(false)));
			}
		}

		function updatePanel(zero) {
			if (!active) return;
			const { options, rest } = probabilities(active.item, T);
			for (const row of dist.children) {
				const isRest = row.dataset.i === 'rest';
				const i = isRest ? -1 : Number(row.dataset.i);
				const p = isRest ? rest : options[i];
				row.querySelector('i').style.setProperty('--p', zero ? '0%' : `${(p * 100).toFixed(1)}%`);
				row.querySelector('.dist-pct').textContent = percent(p);
				if (!isRest) {
					const chosen = row.classList.contains('is-chosen');
					row.setAttribute('aria-label', `${active.item.b[i].t}, ${percent(p)}${chosen ? ', in the sentence' : ''}`);
				}
			}
		}

		function place(anchor) {
			if (!anchor || !anchor.isConnected) return;
			dist.style.setProperty('--x', '0px');
			const s = stage.getBoundingClientRect();
			const a = anchor.getBoundingClientRect();
			const g = gen.getBoundingClientRect();
			const width = dist.getBoundingClientRect().width;
			const wanted = a.left - s.left;
			const x = clamp(wanted, 0, Math.max(0, s.width - width));
			dist.style.setProperty('--x', `${x}px`);
			const onLastLine = g.bottom - a.bottom < a.height * 0.5;
			const stem = dist.getBoundingClientRect().top - a.bottom;
			dist.style.setProperty('--stem', onLastLine && Math.abs(x - wanted) < 1 ? `${Math.max(0, stem)}px` : '0px');
		}

		/* Generation */

		async function stream(tokens, { first = 0, focus = null } = {}) {
			const id = ++run;
			const instant = reduceMotion.matches;
			busy = true;
			follow.hidden = true;
			outEl.append(caret);

			for (let k = 0; k < tokens.length; k += 1) {
				const tok = tokens[k];
				if (!instant && k >= first) {
					if (tok.item.b) {
						showPanel(tok, { thinking: true, anchor: caret });
						await wait(560);
						if (id !== run) return;
						dist.querySelector(`[data-i="${tok.choice}"]`)?.classList.add('is-chosen');
						await wait(240);
						if (id !== run) return;
					} else {
						await wait(45 + Math.random() * 65);
						if (id !== run) return;
					}
				}
				append(tok, !instant && k >= first);
				if (focus && tok === focus) showPanel(tok);
			}

			caret.remove();
			busy = false;
			finish(focus);
		}

		function finish(focus) {
			const target = focus || out.find((t) => t.item.b);
			if (target) showPanel(target);

			let go = null;
			for (const tok of out) {
				if (tok.item.b && tok.item.b[tok.choice].go) go = tok.item.b[tok.choice].go;
			}
			if (go) {
				const isRole = go.startsWith('role:');
				follow.textContent = FOLLOW_TEXT[isRole ? 'role' : go] || 'Read more';
				follow.href = isRole ? '#work' : go;
				follow.dataset.role = isRole ? go.slice(5) : '';
				follow.hidden = false;
			}
		}

		function choose(tok, i) {
			if (!busy && i === tok.choice) return;
			run += 1; // stop anything in progress
			const at = out.indexOf(tok);
			truncate(at === -1 ? out.length : at);
			const picked = { item: tok.item, choice: i, before: tok.before };
			const rest = plan(enter(tok.before, tok.item.b[i]), T, false);
			stream([picked, ...rest], { first: 1, focus: picked });
		}

		tempInput.addEventListener('input', () => {
			T = Number(tempInput.value);
			tempOut.value = T.toFixed(2);
			out.forEach(paint);
			if (active && !dist.hidden) updatePanel(false);
		});

		resample.addEventListener('click', () => {
			const id = ++run;
			const current = sentenceOf(out);
			let next = plan(ROOT, T, false);
			// Rolling the same sentence twice in a row feels broken, so reroll.
			for (let n = 0; n < 8 && sentenceOf(next) === current; n += 1) next = plan(ROOT, T, false);
			out.forEach((t) => t.el.classList.add('is-leaving'));
			wait(reduceMotion.matches ? 0 : 190).then(() => {
				if (id !== run) return;
				truncate(0);
				stream(next);
			});
		});

		follow.addEventListener('click', () => {
			if (follow.dataset.role) {
				document.dispatchEvent(new CustomEvent('timeline:select', { detail: follow.dataset.role }));
			}
		});

		let resizeFrame = 0;
		window.addEventListener('resize', () => {
			cancelAnimationFrame(resizeFrame);
			resizeFrame = requestAnimationFrame(() => {
				if (active && active.el && !busy) place(active.el);
			});
		});

		// First visit: the likeliest sentence, written out live.
		outEl.replaceChildren();
		gen.classList.add('is-live');
		const opening = plan(ROOT, T, true);
		if (reduceMotion.matches) stream(opening);
		else wait(500).then(() => stream(opening));
	}

	/* ==================================================================
	 * 2. Training run
	 * ================================================================== */

	const SVG_NS = 'http://www.w3.org/2000/svg';

	function svg(tag, attrs, parent) {
		const node = document.createElementNS(SVG_NS, tag);
		for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
		if (parent) parent.append(node);
		return node;
	}

	const toYear = (value, endOfMonth) => {
		const [y, m] = value.split('-').map(Number);
		return y + (m - 1 + (endOfMonth ? 1 : 0)) / 12;
	};

	const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
	const SHORT_MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

	function monthOf(t) {
		const y = Math.floor(t + 1e-6);
		const m = clamp(Math.floor((t - y) * 12 + 1e-6), 0, 11);
		return { y, m };
	}

	// Moments when I moved into something new. The curve spikes, then falls.
	// h is multiplicative: 1 doubles the loss at the peak.
	const SHIFTS = [
		{ t: 2016.7, h: 0.55, tau: 0.6 },
		{ t: 2019.67, h: 0.85, tau: 0.42, label: 'First data science job', anchor: 'end', minor: true },
		{ t: 2020.67, h: 1.05, tau: 0.5, label: 'Master’s in Paris', anchor: 'start' },
		{ t: 2026.5, h: 1.35, tau: 0.38, label: 'Joined Mistral AI', anchor: 'end' },
	];

	// Papers and awards, placed on the curve. Where only the year is known,
	// the position within the year is approximate and only the year is shown.
	const EVENTS = [
		{ t: 2016.25, year: 2016, text: 'Bronze, Caucasus University logic and math competition' },
		{ t: 2016.42, year: 2016, text: 'Finalist, national olympiad in math and physics' },
		{ t: 2016.58, year: 2016, text: 'Full merit scholarship, San Diego State' },
		{ t: 2019.35, year: 2019, text: 'First in category, San Diego Big Data Hackathon' },
		{ t: 2019.88, year: 2019, text: 'First in category, TBC Datathon' },
		{ t: 2022.35, year: 2022, text: 'Paper: Combining Embeddings and Rules for Fact Prediction' },
		{ t: 2022.72, year: 2022, text: 'Master’s thesis graded 18/20' },
		{ t: 2022.92, year: 2022, text: 'Second of 120 teams, Bank of Georgia Data Challenge' },
		{ t: 2023.45, year: 2023, text: 'Paper at SPWLA 2023, sonic and borehole images' },
		{ t: 2023.85, year: 2023, text: 'Third place, Bank of Georgia NLP challenge' },
		{ t: 2025.45, year: 2025, text: 'Paper at SPWLA 2025: TAUNet' },
		{ t: 2025.62, year: 2025, text: 'Georgia’s team wins bronze at the International AI Olympiad' },
	];

	const SCHOOL_START = 2010.67;

	// Drawn on a log scale, like most loss plots, so later years keep their
	// shape instead of flattening against the floor.
	const LOSS_LO = 0.028;
	const LOSS_HI = 1.2;

	function loss(t) {
		const d = Math.max(0, t - SCHOOL_START - 0.3);
		const base = 0.9 * Math.exp(-d / 2.6) + 0.12 * Math.exp(-d / 10) + 0.02;
		let spike = 1;
		for (const s of SHIFTS) {
			if (t > s.t) {
				const e = t - s.t;
				spike += s.h * (1 - Math.exp(-e / 0.05)) * Math.exp(-e / s.tau);
			}
		}
		return base * spike;
	}

	const lossY = (v) => (Math.log(v) - Math.log(LOSS_LO)) / (Math.log(LOSS_HI) - Math.log(LOSS_LO));

	function mulberry32(seed) {
		let a = seed >>> 0;
		return () => {
			a = (a + 0x6d2b79f5) >>> 0;
			let t = a;
			t = Math.imul(t ^ (t >>> 15), t | 1);
			t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
			return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
		};
	}

	function initRun() {
		const root = $('#run');
		const readout = $('#run-readout');
		if (!root) return;

		const now = (() => {
			const d = new Date();
			return d.getFullYear() + (d.getMonth() + (d.getDate() - 1) / 31) / 12;
		})();

		const roles = [...document.querySelectorAll('.role[data-start]')].map((el) => ({
			id: el.id.replace(/^role-/, ''),
			el,
			label: el.dataset.label,
			kind: el.dataset.kind,
			when: $('.role-when', el)?.textContent.trim() || '',
			start: toYear(el.dataset.start, false),
			stop: el.dataset.end ? toYear(el.dataset.end, true) : now,
			ongoing: !el.dataset.end,
		})).sort((a, b) => a.start - b.start || a.stop - b.stop);

		const T0 = 2010.4;
		const T1 = now + 0.3;
		let cursor = now;
		let selected = roles.some((r) => r.id === 'mistral') ? 'mistral' : roles[roles.length - 1].id;

		// The raw, noisy curve: fixed seed so it looks the same every visit.
		const rand = mulberry32(2010);
		const gauss = () => {
			let u = 0;
			while (!u) u = rand();
			return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
		};
		const SAMPLES = 760;
		let noise = 0;
		const raw = [];
		for (let k = 0; k <= SAMPLES; k += 1) {
			const t = T0 + ((now - T0) * k) / SAMPLES;
			noise = 0.5 * noise + 0.5 * clamp(gauss(), -2.4, 2.4);
			// Steadier with experience: the noise narrows over the years.
			const amp = 0.24 - 0.1 * ((t - T0) / (now - T0));
			raw.push([t, clamp(loss(t) * (1 + amp * noise), LOSS_LO, LOSS_HI)]);
		}

		let ctx = null; // geometry and nodes from the latest draw

		function draw() {
			const W = Math.round(root.clientWidth);
			if (!W) return;
			const narrow = W < 640;
			const top = 44;
			const ch = narrow ? 150 : 230;
			const axisY = top + ch + 26;
			const lane0 = axisY + 14;
			const rowH = narrow ? 24 : 26;
			const H = lane0 + roles.length * rowH + 4;
			const x = (t) => ((t - T0) / (T1 - T0)) * W;
			const y = (v) => top + (1 - lossY(v)) * ch;

			const s = svg('svg', {
				class: 'run-svg',
				width: W,
				height: H,
				viewBox: `0 0 ${W} ${H}`,
				tabindex: '0',
				role: 'group',
				'aria-label': 'Career timeline from 2010 to now. Use the left and right arrow keys to move through time.',
			});
			svg('rect', { class: 'frame', x: 0.75, y: 0.75, width: W - 1.5, height: H - 1.5 }, s);

			// Ongoing roles fade out at the right end.
			const defs = svg('defs', {}, s);
			const grad = svg('linearGradient', { id: 'run-fade', x1: 0, x2: 1, y1: 0, y2: 0 }, defs);
			svg('stop', { offset: '0', 'stop-color': '#fff' }, grad);
			svg('stop', { offset: '0.55', 'stop-color': '#fff' }, grad);
			svg('stop', { offset: '1', 'stop-color': '#fff', 'stop-opacity': '0.15' }, grad);
			const mask = svg('mask', { id: 'run-ongoing', maskContentUnits: 'objectBoundingBox' }, defs);
			svg('rect', { width: 1, height: 1, fill: 'url(#run-fade)' }, mask);

			// Warmup: school.
			svg('rect', { class: 'warm', x: x(T0), y: top - 8, width: x(2016.5) - x(T0), height: ch + 8 }, s);
			svg('text', { class: 'note-label', x: x(T0) + 10, y: top + ch - 10 }, s).textContent = 'Warmup';

			// Year grid and labels.
			for (let yr = Math.ceil(T0); yr <= Math.floor(T1); yr += 1) {
				svg('line', { class: 'grid', x1: x(yr), x2: x(yr), y1: top - 8, y2: H }, s);
				if (!narrow || yr % 2 === 0) {
					svg('text', { class: 'year', x: x(yr) + 4, y: axisY - 2 }, s).textContent = narrow ? `’${String(yr).slice(2)}` : yr;
				}
			}
			svg('line', { class: 'axis', x1: 0, x2: W, y1: top + ch + 6, y2: top + ch + 6 }, s);

			// Curves.
			const rawPath = raw.map(([t, v], k) => `${k ? 'L' : 'M'}${x(t).toFixed(1)},${y(v).toFixed(1)}`).join('');
			svg('path', { class: 'raw', d: rawPath }, s);
			let smoothPath = '';
			const steps = 420;
			for (let k = 0; k <= steps; k += 1) {
				const t = T0 + ((now - T0) * k) / steps;
				smoothPath += `${k ? 'L' : 'M'}${x(t).toFixed(1)},${y(loss(t)).toFixed(1)}`;
			}
			svg('path', { class: 'smooth', d: smoothPath }, s);

			// Spike annotations.
			for (const sh of SHIFTS) {
				if (!sh.label || (narrow && sh.minor)) continue;
				const tp = sh.t + 0.14;
				const px = x(tp);
				const py = y(loss(tp) * 1.35) - 4;
				svg('line', { class: 'shift-line', x1: px, x2: px, y1: py, y2: py - 14 }, s);
				let anchor = sh.anchor;
				if (anchor === 'start' && px + 140 > W) anchor = 'end';
				svg('text', {
					class: 'shift-label', x: anchor === 'end' ? px + 4 : px - 4, y: py - 20, 'text-anchor': anchor,
				}, s).textContent = sh.label;
			}

			// Now: still training.
			const nx = x(now);
			const ny = y(loss(now));
			if (!reduceMotion.matches) svg('circle', { class: 'now-ring', cx: nx, cy: ny, r: 4 }, s);
			svg('circle', { class: 'now-dot', cx: nx, cy: ny, r: 4 }, s);

			// Events.
			const evNodes = EVENTS.filter((e) => e.t <= now).map((e) => {
				const node = svg('circle', { class: 'ev', cx: x(e.t), cy: y(loss(e.t)), r: 3.5 }, s);
				return { e, node, px: x(e.t), py: y(loss(e.t)) };
			});

			// Rows.
			const rowNodes = roles.map((r, k) => {
				const yc = lane0 + k * rowH + rowH / 2;
				const g = svg('g', {
					class: `row row-${r.kind}`,
					tabindex: '0',
					role: 'button',
					'aria-label': `${r.label}, ${r.when}. Show details`,
				}, s);
				svg('rect', { class: 'row-hit', x: 0, y: yc - rowH / 2, width: W, height: rowH }, g);
				const x0 = x(r.start);
				const x1 = Math.max(x0 + 4, x(r.stop));
				const bar = svg('rect', {
					class: 'row-bar', x: x0, y: yc - 3.5, width: x1 - x0, height: 7, rx: 3.5,
				}, g);
				if (r.ongoing) bar.setAttribute('mask', 'url(#run-ongoing)');
				const label = svg('text', { class: 'row-label', x: x1 + 8, y: yc + 4.5 }, g);
				label.textContent = r.label;
				g.addEventListener('click', () => select(r.id));
				g.addEventListener('keydown', (ev) => {
					if (ev.key === 'Enter' || ev.key === ' ') {
						ev.preventDefault();
						select(r.id);
					}
				});
				return { r, g, label, x0, x1 };
			});

			// Event label and cursor sit on top.
			const evLabel = svg('text', { class: 'ev-label', visibility: 'hidden' }, s);
			const cursorG = svg('g', { 'pointer-events': 'none' }, s);
			svg('line', { class: 'cursor-line', x1: 0, x2: 0, y1: 22, y2: H }, cursorG);
			const pill = svg('rect', { class: 'cursor-pill', x: 0, y: 4, height: 20, rx: 10 }, cursorG);
			const pillText = svg('text', { class: 'cursor-text', x: 0, y: 18, 'text-anchor': 'middle' }, cursorG);

			root.replaceChildren(s);

			// Labels that would cross the "now" line go before the bar.
			for (const n of rowNodes) {
				const len = n.label.getComputedTextLength();
				if (n.x1 + 8 + len > nx - 8) {
					n.label.setAttribute('x', n.x0 - 8);
					n.label.setAttribute('text-anchor', 'end');
				}
			}

			s.addEventListener('pointermove', (ev) => setCursor(tFromEvent(ev)));
			s.addEventListener('pointerdown', (ev) => setCursor(tFromEvent(ev)));
			s.addEventListener('keydown', (ev) => {
				const step = ev.shiftKey ? 1 : 1 / 12;
				if (ev.key === 'ArrowLeft') setCursor(cursor - step);
				else if (ev.key === 'ArrowRight') setCursor(cursor + step);
				else if (ev.key === 'Home') setCursor(T0);
				else if (ev.key === 'End') setCursor(now);
				else return;
				ev.preventDefault();
			});

			ctx = { s, W, x, rowNodes, evNodes, evLabel, cursorG, pill, pillText };
			setCursor(cursor);
			select(selected, true);
		}

		function tFromEvent(ev) {
			const rect = ctx.s.getBoundingClientRect();
			return T0 + ((ev.clientX - rect.left) / rect.width) * (T1 - T0);
		}

		function setCursor(t) {
			if (!ctx) return;
			cursor = clamp(t, SCHOOL_START, now);
			const cx = ctx.x(cursor);
			ctx.cursorG.setAttribute('transform', `translate(${cx.toFixed(1)},0)`);

			const atNow = now - cursor < 0.04;
			const { y: yr, m } = monthOf(cursor);
			ctx.pillText.textContent = atNow ? 'Now' : `${SHORT_MONTHS[m]} ${yr}`;
			const pw = ctx.pillText.getComputedTextLength() + 20;
			const px = clamp(cx - pw / 2, 0, ctx.W - pw) - cx;
			ctx.pill.setAttribute('x', px.toFixed(1));
			ctx.pill.setAttribute('width', pw.toFixed(1));
			ctx.pillText.setAttribute('x', (px + pw / 2).toFixed(1));

			const on = [];
			for (const n of ctx.rowNodes) {
				const isOn = n.r.start <= cursor && cursor <= n.r.stop;
				n.g.classList.toggle('is-on', isOn);
				if (isOn) on.push(n.r);
			}

			let near = null;
			let best = 12;
			for (const n of ctx.evNodes) {
				const d = Math.abs(n.px - cx);
				if (d < best) {
					best = d;
					near = n;
				}
			}
			for (const n of ctx.evNodes) {
				const isNear = n === near;
				n.node.classList.toggle('is-near', isNear);
				n.node.setAttribute('r', isNear ? 5.5 : 3.5);
			}
			if (near) {
				const right = near.px < ctx.W * 0.6;
				ctx.evLabel.setAttribute('x', near.px + (right ? 10 : -10));
				ctx.evLabel.setAttribute('y', near.py - 12);
				ctx.evLabel.setAttribute('text-anchor', right ? 'start' : 'end');
				ctx.evLabel.textContent = near.e.text;
				ctx.evLabel.setAttribute('visibility', 'visible');
			} else {
				ctx.evLabel.setAttribute('visibility', 'hidden');
			}

			if (readout) {
				const date = document.createElement('strong');
				date.textContent = atNow ? 'Now' : `${MONTHS[m]} ${yr}`;
				const items = on.map((r) => {
					const span = document.createElement('span');
					span.className = `ro-item${r.kind === 'study' ? ' is-study' : ''}`;
					span.textContent = r.label;
					return span;
				});
				if (near) {
					const ev = document.createElement('span');
					ev.className = 'ro-event';
					ev.textContent = `${near.e.text} (${near.e.year})`;
					items.push(ev);
				}
				readout.replaceChildren(date, ...items);
			}
		}

		function select(id, quiet) {
			if (!roles.some((r) => r.id === id)) return;
			selected = id;
			for (const r of roles) r.el.classList.toggle('is-shown', r.id === id);
			if (ctx) for (const n of ctx.rowNodes) n.g.classList.toggle('is-selected', n.r.id === id);
			if (!quiet) {
				const role = roles.find((r) => r.id === id);
				const mid = Math.min(now, (role.start + role.stop) / 2);
				setCursor(clamp(mid, role.start, role.stop));
			}
		}

		document.addEventListener('timeline:select', (ev) => select(ev.detail));

		draw();
		let lastWidth = root.clientWidth;
		new ResizeObserver(() => {
			if (root.clientWidth !== lastWidth) {
				lastWidth = root.clientWidth;
				draw();
			}
		}).observe(root);
		if (document.fonts && document.fonts.ready) document.fonts.ready.then(draw);
	}

	/* ==================================================================
	 * 3. Contact
	 * ================================================================== */

	function initCompose() {
		const form = $('#compose');
		if (!form) return;
		form.addEventListener('submit', (ev) => {
			ev.preventDefault();
			const body = form.elements.body.value.trim();
			const subject = form.elements.subject.value;
			const address = form.getAttribute('action').replace(/^mailto:/, '');
			let href = `mailto:${address}?subject=${encodeURIComponent(subject)}`;
			if (body) href += `&body=${encodeURIComponent(body)}`;
			window.location.href = href;
		});
	}

	initModel();
	initRun();
	initCompose();
})();

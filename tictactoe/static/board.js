// Drawing helpers for the 9x9 board, shared by the start page and the game page.
// Stones sit inside the squares. Square names are chess-style: columns a-i left to
// right, rows 1-9 bottom to top. Player 1 (moves first) is black, -1 is white.
const Goban = (() => {
    const N = 9;
    const SIZE = 720;            // logical canvas size; scaled up for high-DPI screens
    const MARGIN = 44;           // wood around the grid, holds the coordinate labels
    const GAP = (SIZE - 2 * MARGIN) / N;    // side of one square
    const FILES = 'abcdefghi';

    const C = {
        kaya: '#D8A95E',
        ink: '#24180B',
        shell: '#F3EEE4',
        signal: '#2B7FB0',
    };

    const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    function setup(canvas) {
        const dpr = Math.max(1, Math.min(window.devicePixelRatio || 1, 3));
        canvas.width = SIZE * dpr;
        canvas.height = SIZE * dpr;
        const ctx = canvas.getContext('2d');
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        return ctx;
    }

    function point(idx) {
        return { x: MARGIN + (idx % N + 0.5) * GAP, y: MARGIN + (Math.floor(idx / N) + 0.5) * GAP };
    }

    function squareName(idx) {
        return FILES[idx % N] + (N - Math.floor(idx / N));
    }

    // Square under a pointer position, or -1 if it's off the grid.
    function indexAt(canvas, clientX, clientY) {
        const rect = canvas.getBoundingClientRect();
        const x = (clientX - rect.left) * (SIZE / rect.width);
        const y = (clientY - rect.top) * (SIZE / rect.height);
        const col = Math.floor((x - MARGIN) / GAP);
        const row = Math.floor((y - MARGIN) / GAP);
        if (row < 0 || row >= N || col < 0 || col >= N) return -1;
        return row * N + col;
    }

    // underGrid, if given, paints between the wood and the grid lines (e.g. a heatmap)
    function drawBoard(ctx, underGrid) {
        // Wood with a few faint, fixed grain lines
        ctx.fillStyle = C.kaya;
        ctx.fillRect(0, 0, SIZE, SIZE);
        ctx.save();
        ctx.globalAlpha = 0.07;
        ctx.strokeStyle = C.ink;
        for (let i = 0; i < 14; i++) {
            const y = 20 + i * 52 + (i % 3) * 7;
            ctx.lineWidth = 1 + (i % 4);
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.bezierCurveTo(SIZE * 0.3, y + 10, SIZE * 0.6, y - 12, SIZE, y + 4);
            ctx.stroke();
        }
        ctx.restore();

        if (underGrid) underGrid(ctx);

        // Grid
        ctx.strokeStyle = C.ink;
        ctx.lineWidth = 1.5;
        const end = MARGIN + N * GAP;
        for (let i = 0; i <= N; i++) {
            const p = MARGIN + i * GAP;
            ctx.beginPath();
            ctx.moveTo(p, MARGIN);
            ctx.lineTo(p, end);
            ctx.moveTo(MARGIN, p);
            ctx.lineTo(end, p);
            ctx.stroke();
        }
        ctx.lineWidth = 3;
        ctx.strokeRect(MARGIN, MARGIN, end - MARGIN, end - MARGIN);

        // Coordinates: letters along the bottom, numbers down the left
        ctx.fillStyle = 'rgba(36, 24, 11, 0.7)';
        ctx.font = '700 20px "Atkinson Hyperlegible", system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        for (let i = 0; i < N; i++) {
            const p = MARGIN + (i + 0.5) * GAP;
            ctx.fillText(FILES[i], p, SIZE - MARGIN / 2);
            ctx.fillText(String(N - i), MARGIN / 2, p);
        }
    }

    function drawStone(ctx, idx, player, opts = {}) {
        const { alpha = 1, scale = 1 } = opts;
        const { x, y } = point(idx);
        const r = GAP * 0.4 * scale;
        ctx.save();
        ctx.globalAlpha = alpha;
        if (alpha === 1) {
            ctx.shadowColor = 'rgba(0, 0, 0, 0.35)';
            ctx.shadowBlur = 6;
            ctx.shadowOffsetX = 2;
            ctx.shadowOffsetY = 3;
        }
        const g = ctx.createRadialGradient(x - r * 0.35, y - r * 0.4, r * 0.1, x, y, r);
        if (player === 1) {
            g.addColorStop(0, '#5a5a5a');
            g.addColorStop(1, '#0e0e0e');
        } else {
            g.addColorStop(0, '#ffffff');
            g.addColorStop(1, '#d8d2c4');
        }
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, 2 * Math.PI);
        ctx.fill();
        ctx.restore();
    }

    // Small ring on the most recent stone, contrasting with the stone's color
    function drawLastMove(ctx, idx, player) {
        const { x, y } = point(idx);
        ctx.strokeStyle = player === 1 ? C.shell : C.ink;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(x, y, GAP * 0.18, 0, 2 * Math.PI);
        ctx.stroke();
    }

    function drawStones(ctx, state, animating = {}) {
        for (let i = 0; i < N * N; i++) {
            if (state[i] === 0) continue;
            const a = animating[i];
            drawStone(ctx, i, state[i], a ? { alpha: a.alpha, scale: a.scale } : {});
        }
    }

    // Returns [first, last] indices of a five-in-a-row, or null.
    function findFive(state) {
        const dirs = [[0, 1], [1, 0], [1, 1], [1, -1]];
        for (let r = 0; r < N; r++) {
            for (let c = 0; c < N; c++) {
                const p = state[r * N + c];
                if (p === 0) continue;
                for (const [dr, dc] of dirs) {
                    const er = r + 4 * dr, ec = c + 4 * dc;
                    if (er < 0 || er >= N || ec < 0 || ec >= N) continue;
                    let k = 1;
                    while (k < 5 && state[(r + k * dr) * N + (c + k * dc)] === p) k++;
                    if (k === 5) return [r * N + c, er * N + ec];
                }
            }
        }
        return null;
    }

    function drawFiveLine(ctx, five, progress = 1, color = C.signal) {
        const a = point(five[0]), b = point(five[1]);
        const ex = a.x + (b.x - a.x) * progress, ey = a.y + (b.y - a.y) * progress;
        ctx.save();
        ctx.lineCap = 'round';
        // Dark outline so a light line still reads on wood and on white stones
        for (const [style, width] of [['rgba(36, 24, 11, 0.6)', 12], [color, 8]]) {
            ctx.strokeStyle = style;
            ctx.lineWidth = width;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(ex, ey);
            ctx.stroke();
        }
        ctx.restore();
    }

    // Redraw once the board font is actually loaded (fonts.ready can resolve before
    // a canvas-only font has even been requested)
    function onFontReady(draw) {
        if (!document.fonts) return;
        document.fonts.load('700 20px "Atkinson Hyperlegible"').then(draw, () => {});
    }

    return {
        N, SIZE, GAP, C, prefersReducedMotion,
        setup, point, squareName, indexAt,
        drawBoard, drawStone, drawStones, drawLastMove, findFive, drawFiveLine, onFontReady,
    };
})();

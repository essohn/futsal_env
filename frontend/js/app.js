/**
 * Main application — connects UI, WebSocket, renderer, and input.
 */
(function () {
    const renderer = new GameRenderer('game-canvas');
    const socket = new GameSocket();
    const interpolator = new StateInterpolator();
    const input = new InputHandler();

    let mode = 'watch'; // 'watch' or 'play'
    let speed = 1;
    let running = false;
    let inputSendInterval = null;

    // UI Elements
    const scoreEl = document.getElementById('score');
    const timerEl = document.getElementById('timer');
    const btnWatch = document.getElementById('btn-watch');
    const btnPlay = document.getElementById('btn-play');
    const btnStart = document.getElementById('btn-start');
    const btnReset = document.getElementById('btn-reset');
    const playHelp = document.getElementById('play-help');
    const eventBanner = document.getElementById('event-banner');
    const speedBtns = document.querySelectorAll('.speed-btn');

    // --- Mode switching ---
    btnWatch.addEventListener('click', () => {
        mode = 'watch';
        btnWatch.classList.add('active');
        btnPlay.classList.remove('active');
        playHelp.classList.add('hidden');
        input.disable();
    });

    btnPlay.addEventListener('click', () => {
        mode = 'play';
        btnPlay.classList.add('active');
        btnWatch.classList.remove('active');
        playHelp.classList.remove('hidden');
        input.enable();
    });

    // --- Speed control ---
    speedBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            speed = parseFloat(btn.dataset.speed);
            speedBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
        });
    });

    // --- Start/Reset ---
    btnStart.addEventListener('click', () => {
        if (running) return;
        startMatch();
    });

    btnReset.addEventListener('click', () => {
        socket.disconnect();
        running = false;
        interpolator.prevState = null;
        interpolator.currState = null;
        renderer.render(null);
        scoreEl.textContent = '0 - 0';
        timerEl.textContent = '00:00';
        btnStart.textContent = 'Start Match';
        if (inputSendInterval) {
            clearInterval(inputSendInterval);
            inputSendInterval = null;
        }
    });

    function startMatch() {
        running = true;
        btnStart.textContent = 'Running...';

        const modelA = document.getElementById('model-a');
        const modelB = document.getElementById('model-b');

        const params = { speed: speed.toString() };
        if (modelA && modelA.value) params.model_a = modelA.value;
        if (modelB && modelB.value) params.model_b = modelB.value;

        socket.onState = (state) => {
            interpolator.pushState(state);

            // Update score
            if (state.score) {
                scoreEl.textContent = `${state.score[0]} - ${state.score[1]}`;
            }

            // Update timer
            if (state.step !== undefined) {
                const seconds = Math.floor(state.step * 0.1);
                const min = Math.floor(seconds / 60);
                const sec = seconds % 60;
                timerEl.textContent =
                    `${min.toString().padStart(2, '0')}:${sec.toString().padStart(2, '0')}`;
            }

            // Event banner
            if (state.event) {
                showBanner(state.event);
            }
        };

        socket.onClose = () => {
            running = false;
            btnStart.textContent = 'Start Match';
            if (inputSendInterval) {
                clearInterval(inputSendInterval);
                inputSendInterval = null;
            }
        };

        socket.connect(mode, params);

        // Send input in play mode
        if (mode === 'play') {
            input.enable();
            inputSendInterval = setInterval(() => {
                if (socket.connected) {
                    socket.send(input.getKeyState());
                }
            }, 1000 / 30);
        }
    }

    function showBanner(event) {
        let text = '';
        switch (event) {
            case 'goal_a': text = 'GOAL!'; break;
            case 'goal_b': text = 'GOAL!'; break;
            case 'kickoff': text = 'KICK OFF'; break;
            case 'full_time': text = 'FULL TIME'; break;
            default: return;
        }

        eventBanner.textContent = text;
        eventBanner.classList.remove('hidden');

        // Reset animation
        eventBanner.style.animation = 'none';
        eventBanner.offsetHeight; // Trigger reflow
        eventBanner.style.animation = '';

        setTimeout(() => {
            eventBanner.classList.add('hidden');
        }, 2000);
    }

    // --- Render loop (60fps) ---
    function renderLoop() {
        const now = performance.now();
        const state = interpolator.getInterpolated(now);
        renderer.render(state);
        requestAnimationFrame(renderLoop);
    }

    // Initial render (empty field)
    renderer.render(null);
    requestAnimationFrame(renderLoop);
})();

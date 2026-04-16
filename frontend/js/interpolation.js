/**
 * State interpolation for smooth 60fps rendering from 30Hz updates.
 */
class StateInterpolator {
    constructor() {
        this.prevState = null;
        this.currState = null;
        this.lastUpdateTime = 0;
        this.updateInterval = 1000 / 30; // 30 Hz expected
    }

    pushState(state) {
        this.prevState = this.currState;
        this.currState = state;
        this.lastUpdateTime = performance.now();
    }

    getInterpolated(now) {
        if (!this.currState) return null;
        if (!this.prevState) return this.currState;

        const elapsed = now - this.lastUpdateTime;
        const t = Math.min(elapsed / this.updateInterval, 1.0);

        return {
            ball: this._lerpArray(this.prevState.ball, this.currState.ball, t),
            players: this.currState.players.map((p, i) => {
                const prev = this.prevState.players[i];
                if (!prev) return p;
                return {
                    x: prev.x + (p.x - prev.x) * t,
                    y: prev.y + (p.y - prev.y) * t,
                    vx: p.vx,
                    vy: p.vy,
                    team: p.team,
                    stamina: p.stamina,
                };
            }),
            score: this.currState.score,
            step: this.currState.step,
            event: this.currState.event || null,
            ball_owned_by: this.currState.ball_owned_by,
        };
    }

    _lerpArray(a, b, t) {
        return a.map((v, i) => v + (b[i] - v) * t);
    }
}

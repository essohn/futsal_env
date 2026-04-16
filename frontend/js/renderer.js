/**
 * Retro pixel-art renderer using HTML5 Canvas.
 * Draws the futsal pitch, players, ball, and UI with a crisp pixel aesthetic.
 */
class GameRenderer {
    constructor(canvasId) {
        this.canvas = document.getElementById(canvasId);
        this.ctx = this.canvas.getContext('2d');

        // Game world dimensions (meters)
        this.fieldLength = 40;
        this.fieldWidth = 20;
        this.goalWidth = 3.6;

        // Display settings
        this.scale = 20;  // pixels per meter
        this.padding = 30; // pixels around field
        this.canvas.width = this.fieldLength * this.scale + this.padding * 2;
        this.canvas.height = this.fieldWidth * this.scale + this.padding * 2;

        // Disable smoothing for crisp pixels
        this.ctx.imageSmoothingEnabled = false;

        // Colors
        this.colors = {
            bg: '#0d1117',
            field: '#1a472a',
            fieldLight: '#1f5231',
            lines: '#ffffff44',
            linesStrong: '#ffffff66',
            goalA: '#ff444488',
            goalB: '#4488ff88',
            teamA: '#ff4444',
            teamALight: '#ff6666',
            teamB: '#4488ff',
            teamBLight: '#66aaff',
            ball: '#ffffff',
            ballShadow: '#00000044',
            glow: '#00ff8833',
            owned: '#ffff00',
        };

        // Animation state
        this.frameCount = 0;
    }

    /**
     * Convert world coords (center = 0,0) to canvas pixel coords.
     */
    worldToScreen(wx, wy) {
        const sx = (wx + this.fieldLength / 2) * this.scale + this.padding;
        const sy = (-wy + this.fieldWidth / 2) * this.scale + this.padding; // flip Y
        return [sx, sy];
    }

    /**
     * Render a full frame from interpolated game state.
     */
    render(state) {
        this.frameCount++;
        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;

        // Clear
        ctx.fillStyle = this.colors.bg;
        ctx.fillRect(0, 0, w, h);

        this._drawField(ctx);
        this._drawGoals(ctx);

        if (!state) return;

        this._drawBallShadow(ctx, state);
        this._drawPlayers(ctx, state);
        this._drawBall(ctx, state);
    }

    _drawField(ctx) {
        const [fx, fy] = this.worldToScreen(-this.fieldLength / 2, this.fieldWidth / 2);
        const fw = this.fieldLength * this.scale;
        const fh = this.fieldWidth * this.scale;

        // Field background with subtle stripe pattern
        ctx.fillStyle = this.colors.field;
        ctx.fillRect(fx, fy, fw, fh);

        // Alternating stripes
        const stripeW = 4 * this.scale;
        ctx.fillStyle = this.colors.fieldLight;
        for (let i = 0; i < fw; i += stripeW * 2) {
            ctx.fillRect(fx + i, fy, stripeW, fh);
        }

        // Field border
        ctx.strokeStyle = this.colors.linesStrong;
        ctx.lineWidth = 2;
        ctx.strokeRect(fx, fy, fw, fh);

        // Center line
        const [cx, cy] = this.worldToScreen(0, this.fieldWidth / 2);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx, cy + fh);
        ctx.strokeStyle = this.colors.lines;
        ctx.lineWidth = 1;
        ctx.stroke();

        // Center circle
        ctx.beginPath();
        ctx.arc(cx, cy + fh / 2, 3 * this.scale, 0, Math.PI * 2);
        ctx.strokeStyle = this.colors.lines;
        ctx.stroke();

        // Center dot
        ctx.beginPath();
        ctx.arc(cx, cy + fh / 2, 3, 0, Math.PI * 2);
        ctx.fillStyle = this.colors.linesStrong;
        ctx.fill();

        // Penalty areas (simplified)
        const penW = 6 * this.scale;
        const penH = 8 * this.scale;
        const penY = cy + (fh - penH) / 2;

        // Left penalty area
        ctx.strokeStyle = this.colors.lines;
        ctx.strokeRect(fx, penY, penW, penH);

        // Right penalty area
        ctx.strokeRect(fx + fw - penW, penY, penW, penH);
    }

    _drawGoals(ctx) {
        const goalDepth = 0.5 * this.scale;
        const goalH = this.goalWidth * this.scale;

        // Left goal (Team B defends)
        const [lx, ly] = this.worldToScreen(-this.fieldLength / 2, this.goalWidth / 2);
        ctx.fillStyle = this.colors.goalB;
        ctx.fillRect(lx - goalDepth, ly, goalDepth, goalH);
        ctx.strokeStyle = this.colors.teamB;
        ctx.lineWidth = 2;
        ctx.strokeRect(lx - goalDepth, ly, goalDepth, goalH);

        // Right goal (Team A defends... wait, Team A attacks +X, so right goal is Team A's target)
        const [rx, ry] = this.worldToScreen(this.fieldLength / 2, this.goalWidth / 2);
        ctx.fillStyle = this.colors.goalA;
        ctx.fillRect(rx, ry, goalDepth, goalH);
        ctx.strokeStyle = this.colors.teamA;
        ctx.lineWidth = 2;
        ctx.strokeRect(rx, ry, goalDepth, goalH);
    }

    _drawBallShadow(ctx, state) {
        const [bx, by] = this.worldToScreen(state.ball[0], state.ball[1]);
        ctx.beginPath();
        ctx.ellipse(bx + 2, by + 3, 5, 3, 0, 0, Math.PI * 2);
        ctx.fillStyle = this.colors.ballShadow;
        ctx.fill();
    }

    _drawBall(ctx, state) {
        const [bx, by] = this.worldToScreen(state.ball[0], state.ball[1]);
        const r = 5;

        // Ball glow
        ctx.beginPath();
        ctx.arc(bx, by, r + 3, 0, Math.PI * 2);
        ctx.fillStyle = this.colors.glow;
        ctx.fill();

        // Ball body
        ctx.beginPath();
        ctx.arc(bx, by, r, 0, Math.PI * 2);
        ctx.fillStyle = this.colors.ball;
        ctx.fill();

        // Ball highlight (pixel art style)
        ctx.fillStyle = '#ffffff88';
        ctx.fillRect(Math.floor(bx - 2), Math.floor(by - 2), 2, 2);
    }

    _drawPlayers(ctx, state) {
        for (let i = 0; i < state.players.length; i++) {
            const p = state.players[i];
            this._drawPlayer(ctx, p, i, state.ball_owned_by === i);
        }
    }

    _drawPlayer(ctx, player, index, hasBall) {
        const [sx, sy] = this.worldToScreen(player.x, player.y);
        const isTeamA = player.team === 0;
        const mainColor = isTeamA ? this.colors.teamA : this.colors.teamB;
        const lightColor = isTeamA ? this.colors.teamALight : this.colors.teamBLight;
        const r = 8;

        // Player shadow
        ctx.beginPath();
        ctx.ellipse(sx + 1, sy + r + 2, r - 1, 3, 0, 0, Math.PI * 2);
        ctx.fillStyle = '#00000033';
        ctx.fill();

        // Ownership indicator (ring)
        if (hasBall) {
            ctx.beginPath();
            ctx.arc(sx, sy, r + 4, 0, Math.PI * 2);
            ctx.strokeStyle = this.colors.owned;
            ctx.lineWidth = 2;
            ctx.stroke();
        }

        // Body (pixel art: blocky circle)
        ctx.beginPath();
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.fillStyle = mainColor;
        ctx.fill();

        // Highlight
        ctx.fillStyle = lightColor;
        ctx.fillRect(Math.floor(sx - 3), Math.floor(sy - 5), 4, 3);

        // Player number
        const num = index < 5 ? index + 1 : index - 4;
        ctx.fillStyle = '#fff';
        ctx.font = '8px monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(num, sx, sy + 1);

        // Stamina bar
        const staminaPct = player.stamina / 100;
        const barW = 12;
        const barH = 2;
        const barX = sx - barW / 2;
        const barY = sy + r + 4;

        ctx.fillStyle = '#333';
        ctx.fillRect(barX, barY, barW, barH);
        ctx.fillStyle = staminaPct > 0.3 ? '#00ff88' : '#ff4444';
        ctx.fillRect(barX, barY, barW * staminaPct, barH);
    }
}

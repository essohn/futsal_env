/**
 * Keyboard input handler for human play mode.
 */
class InputHandler {
    constructor() {
        this.keys = {};
        this.active = false;

        this._onKeyDown = (e) => {
            if (!this.active) return;
            this.keys[e.key] = true;
            // Prevent scrolling with arrow keys/space
            if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', ' '].includes(e.key)) {
                e.preventDefault();
            }
        };

        this._onKeyUp = (e) => {
            if (!this.active) return;
            this.keys[e.key] = false;
        };

        document.addEventListener('keydown', this._onKeyDown);
        document.addEventListener('keyup', this._onKeyUp);
    }

    enable() {
        this.active = true;
        this.keys = {};
    }

    disable() {
        this.active = false;
        this.keys = {};
    }

    getKeyState() {
        return {
            keys: {
                w: !!this.keys['w'] || !!this.keys['W'],
                a: !!this.keys['a'] || !!this.keys['A'],
                s: !!this.keys['s'] || !!this.keys['S'],
                d: !!this.keys['d'] || !!this.keys['D'],
                ArrowUp: !!this.keys['ArrowUp'],
                ArrowDown: !!this.keys['ArrowDown'],
                ArrowLeft: !!this.keys['ArrowLeft'],
                ArrowRight: !!this.keys['ArrowRight'],
                space: !!this.keys[' '],
                shift: !!this.keys['Shift'],
            }
        };
    }
}

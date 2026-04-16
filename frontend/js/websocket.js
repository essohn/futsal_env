/**
 * WebSocket client for game state streaming.
 */
class GameSocket {
    constructor() {
        this.ws = null;
        this.onState = null;  // callback(stateDict)
        this.onError = null;
        this.onClose = null;
        this.connected = false;
    }

    connect(mode = 'watch', params = {}) {
        this.disconnect();

        const wsProtocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        const queryStr = new URLSearchParams(params).toString();
        const endpoint = mode === 'play' ? 'play' : 'watch';
        const url = `${wsProtocol}//${location.host}/ws/${endpoint}${queryStr ? '?' + queryStr : ''}`;

        this.ws = new WebSocket(url);

        this.ws.onopen = () => {
            this.connected = true;
            console.log(`[WS] Connected: ${endpoint}`);
        };

        this.ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                if (data.error) {
                    console.error('[WS] Server error:', data.error);
                    if (this.onError) this.onError(data.error);
                } else if (this.onState) {
                    this.onState(data);
                }
            } catch (e) {
                console.error('[WS] Parse error:', e);
            }
        };

        this.ws.onclose = () => {
            this.connected = false;
            console.log('[WS] Disconnected');
            if (this.onClose) this.onClose();
        };

        this.ws.onerror = (e) => {
            console.error('[WS] Error:', e);
            if (this.onError) this.onError(e);
        };
    }

    send(data) {
        if (this.ws && this.connected) {
            this.ws.send(typeof data === 'string' ? data : JSON.stringify(data));
        }
    }

    disconnect() {
        if (this.ws) {
            this.ws.close();
            this.ws = null;
            this.connected = false;
        }
    }
}

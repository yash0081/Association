import { Store, LoggingStore, createStore, clone } from "./store.js";

function render(state) {
  return `count=${state.count}`;
}

export function boot() {
  const store = createStore({ count: 0 });
  store.subscribe(render);
  store.set({ count: 1 });
  return clone(store.state);
}

export class App {
  constructor() {
    this.store = new LoggingStore({ count: 0 });
  }

  increment() {
    this.store.set({ count: this.store.state.count + 1 });
    return render(this.store.state);
  }
}

export const plain = new Store({ count: 5 });

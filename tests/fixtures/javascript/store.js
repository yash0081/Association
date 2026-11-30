// A tiny observable store.
export function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

export class Store {
  constructor(initial) {
    this.state = clone(initial);
    this.listeners = [];
  }

  subscribe(fn) {
    this.listeners.push(fn);
    return () => this.listeners.splice(this.listeners.indexOf(fn), 1);
  }

  set(next) {
    this.state = clone(next);
    this.notify();
  }

  notify() {
    for (const fn of this.listeners) fn(this.state);
  }
}

export class LoggingStore extends Store {
  set(next) {
    console.log("set", next);
    super.set(next);
  }
}

export const createStore = (initial) => new Store(initial);

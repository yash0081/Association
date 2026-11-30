export interface Entity {
  id: string;
}

export function newId(prefix: string): string {
  return `${prefix}-${Math.random().toString(36).slice(2)}`;
}

export class Repository<T extends Entity> {
  private items = new Map<string, T>();

  save(item: T): T {
    this.items.set(item.id, item);
    return item;
  }

  find(id: string): T | undefined {
    return this.items.get(id);
  }

  all(): T[] {
    return Array.from(this.items.values());
  }
}

export class AuditedRepository<T extends Entity> extends Repository<T> {
  save(item: T): T {
    console.log("saving", item.id);
    return super.save(item);
  }
}

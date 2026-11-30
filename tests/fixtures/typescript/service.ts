import { AuditedRepository, Repository, newId } from "./repository";
import type { Entity } from "./repository";

export interface User extends Entity {
  name: string;
}

export class UserService {
  private repo: Repository<User> = new AuditedRepository<User>();

  create(name: string): User {
    const user: User = { id: newId("user"), name };
    return this.repo.save(user);
  }

  rename(id: string, name: string): User | undefined {
    const user = this.repo.find(id);
    if (!user) return undefined;
    return this.repo.save({ ...user, name });
  }
}

export function listNames(service: UserService, ids: string[]): string[] {
  return ids.map((id) => service.rename(id, id)?.name ?? "");
}

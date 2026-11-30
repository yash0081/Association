import React from "react";
import Button, { useToggle } from "./Button";
import type { ButtonProps } from "./Button";

function describe(props: ButtonProps): string {
  return `${props.label}`;
}

export class Panel extends React.Component<{ title: string }> {
  render() {
    return <section>{this.props.title}</section>;
  }
}

export function App() {
  const [open, toggle] = useToggle(false);
  const props: ButtonProps = { label: describe({ label: "x", onPress: toggle }), onPress: toggle };
  return (
    <div>
      <Panel title="demo" />
      {open ? <Button {...props} /> : null}
    </div>
  );
}

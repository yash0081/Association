import React from "react";

export interface ButtonProps {
  label: string;
  onPress: () => void;
}

export function useToggle(initial: boolean): [boolean, () => void] {
  const [on, setOn] = React.useState(initial);
  return [on, () => setOn(!on)];
}

export function Button({ label, onPress }: ButtonProps) {
  return <button onClick={onPress}>{label}</button>;
}

export default Button;

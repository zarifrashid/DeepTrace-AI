import logoImage from "../../assets/a.png";

interface LogoProps {
  showText?: boolean;
  size?: "sm" | "md" | "lg";
  className?: string;
}

const sizes = {
  sm: { height: 28, text: "text-[13px]" },
  md: { height: 36, text: "text-[15px]" },
  lg: { height: 48, text: "text-lg" },
};

export function Logo({ showText = true, size = "md", className = "" }: LogoProps) {
  const { height, text } = sizes[size];

  return (
    <span className={`inline-flex items-center gap-2.5 ${className}`}>
      <img
        src={logoImage}
        alt="DeepTrace"
        height={height}
        className="shrink-0 w-auto object-contain"
        style={{ height }}
        draggable={false}
      />
      {showText && (
        <span className={`font-semibold tracking-tight text-current ${text}`}>
          DEEPTRACE
        </span>
      )}
    </span>
  );
}

export { logoImage };

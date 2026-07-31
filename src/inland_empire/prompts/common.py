from dataclasses import dataclass, field


@dataclass(frozen=True)
class PromptSpec:
    role: str
    task: str
    inputs: str
    rules: list[str] = field(default_factory=list)
    output_contract: str = ""
    failure_mode: str = ""
    examples: str = ""
    notes: str = ""

    def render(self) -> str:
        sections = [
            ("Role", self.role),
            ("Task", self.task),
            ("Inputs", self.inputs),
            (
                "Rules",
                "\n".join(
                    f"{index + 1}. {item}" for index, item in enumerate(self.rules)
                ),
            ),
            ("Output Contract", self.output_contract),
            ("Failure Mode", self.failure_mode),
            ("Examples", self.examples),
            ("Notes", self.notes),
        ]
        return "\n\n".join(
            f"[{title}]\n{body.strip()}"
            for title, body in sections
            if body and body.strip()
        )

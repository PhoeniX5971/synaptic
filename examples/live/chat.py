"""One model call, then the same model streamed."""

import asyncio

from _model import build_model


async def main(model) -> None:
    reply = model.invoke("In one sentence, what is a context window?")
    print(reply.message)
    print(f"[{reply.input_tokens} tokens in, {reply.output_tokens} out]\n")

    async for chunk in model.astream("Now explain it to a ten-year-old in two sentences."):
        if not chunk.is_final:
            print(chunk.text, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main(build_model(instructions="Answer briefly.")))

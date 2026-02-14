import concurrent.futures
import time
import argparse
from openai import OpenAI

# Configuration
API_BASE = "http://localhost:1234/v1"  # Default LM Studio local server URL
MODEL_NAME = "local-model"  # LM Studio uses the loaded model; this can be a placeholder

# OpenAI client configured for LM Studio
client = OpenAI(base_url=API_BASE, api_key="not-needed-for-local")  # LM Studio doesn't require API key


def send_request(request_id, prompt, system_prompt, max_tokens, temperature):
    """
    Send a single chat completion request to the LM Studio API.
    Returns the number of generated tokens (completion_tokens) or 0 on failure.
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    start_time = time.time()
    try:
        response = client.chat.completions.create(model=MODEL_NAME, messages=messages, max_tokens=max_tokens, temperature=temperature)
        duration = time.time() - start_time
        completion_tokens = response.usage.completion_tokens if response.usage else 0
        tokens_per_sec = completion_tokens / duration if duration > 0 else 0.0

        print(f"Request {request_id} completed in {duration:.2f}s | {completion_tokens} tokens | {tokens_per_sec:.2f} tokens/s")
        return completion_tokens
    except Exception as e:
        duration = time.time() - start_time
        print(f"Request {request_id} failed in {duration:.2f}s | 0 tokens | 0.00 tokens/s")
        print(f"   Error: {str(e)}")
        return 0


def main():
    """
    Execute parallel requests with concurrency control using command-line arguments.
    Reports per-request tokens/s and overall achieved tokens/s (wall-clock total).
    """
    parser = argparse.ArgumentParser(description="Execute parallel prompt requests to LM Studio with token/s stats.")
    parser.add_argument("--prompt", required=True, help="The prompt to send for each request.")
    parser.add_argument("--ns", type=int, default=16, help="Number of requests to generate (default: 16).")
    parser.add_argument("--np", type=int, default=16, help="Number of concurrent clients (default: 16).")
    parser.add_argument("--system_prompt", default="You are a helpful assistant.", help="Optional system prompt.")
    parser.add_argument("--max_tokens", type=int, default=16384, help="Max tokens for response (default: 16384).")
    parser.add_argument("--temperature", type=float, default=0.3, help="Temperature for sampling (default: 0.3; Use 0.0 for deterministic).")

    args = parser.parse_args()

    print(f"Starting execution: {args.ns} requests with {args.np} concurrent clients")
    print(f"Prompt: {args.prompt}")
    print("-" * 80)

    start_time = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.np) as executor:
        futures = [executor.submit(send_request, i, args.prompt, args.system_prompt, args.max_tokens, args.temperature) for i in range(1, args.ns + 1)]
        token_counts = [f.result() for f in concurrent.futures.as_completed(futures)]

    total_duration = time.time() - start_time
    total_tokens = sum(token_counts)
    successful = sum(1 for t in token_counts if t > 0)
    overall_tps = total_tokens / total_duration if total_duration > 0 else 0.0

    print("-" * 80)
    print(f"Execution completed: {successful}/{args.ns} successful requests")
    print(f"Total generated tokens: {total_tokens}")
    print(f"Wall-clock time: {total_duration:.2f} seconds")
    print(f"Overall throughput (wall-clock total): {overall_tps:.2f} tokens/s")
    print(f"Average time per request: {total_duration / args.ns:.2f} seconds")


if __name__ == "__main__":
    main()

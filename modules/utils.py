import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def log_message(msg):
    """Logs training progress or steps."""
    logging.info(msg)

def format_accuracy(acc):
    """Formats accuracy as a percentage string."""
    return f"{acc*100:.2f}%"

def handle_error(e):
    """Logs and raises errors."""
    logging.error(f"Error: {e}")
    raise Exception(f"An error occurred: {e}")

"""Receive ESP32 audio and save one CSV for each recording accepted with Y.

Run this file in PyCharm. CSV files are saved next to this script.
The ESP32 records five seconds of audio at 16 kHz.
"""

import csv
import os
import re
import struct
import tempfile
import time
import uuid
from pathlib import Path
import serial
from serial.tools import list_ports

DEFAULT_PORT = "COM3"
BAUDRATE = 921600
PROJECT_FOLDER = Path(__file__).resolve().parent / "csv"
CSV_HEADER = "recording_id,class_id,session,sample_rate_hz,start_sample,pcm_s16"
CLASS_FILE_PREFIXES = {0: "background", 1: "claps", 2: "whistle", 3: "table_taps"}


def send_command(port, command):
    """Send one line, as if typing a command in the Serial Monitor."""
    message = (command + "\n").encode("ascii")
    if port.write(message) != len(message):
        raise serial.SerialException("The command was only partially sent.")
    port.flush()


def read_line(port, deadline):
    """Collect incoming fragments until a complete line is received."""
    data = bytearray()
    while time.monotonic() < deadline:
        data.extend(port.read_until(b"\n", size=4097 - len(data)))
        if len(data) > 4096:
            raise ValueError("The received line exceeds the expected length.")
        if data.endswith(b"\n"):
            return data.decode("ascii", errors="replace").rstrip("\r\n")
    raise TimeoutError("The ESP32 did not respond within the expected time.")


def wait_for_signal(port, signals, seconds=30):
    """Display ESP32 messages and wait for one of the requested signals."""
    deadline = time.monotonic() + seconds
    while True:
        line = read_line(port, deadline)
        if line.startswith(signals):
            return line
        # During recovery, drain data left over from the previous transfer.
        hidden_prefixes = (
            "#",
            "recording_id,",
            "c_",
            "Save this recording",
            "Recording length ",
            "Classes ",
            "Send a class ",
            "Session labels ",
            "After recording, ",
            "Run save_csv.py ",
            "Send csv ",
        )

        if line and not line.startswith(hidden_prefixes):
            print(line)



def synchronize_esp32(port):
    """Request the current state using a unique identifier to ignore old replies."""
    identifier = uuid.uuid4().hex
    prefix = f"#STATE,{identifier},"
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        send_command(port, "state " + identifier)
        try:
            response = wait_for_signal(port, (prefix,), seconds=3)
        except TimeoutError:
            # Some boards reset when the USB serial port is opened.
            continue
        if response == prefix + "CONFIRM":
            # print("Save the recording currently stored on the ESP32? (Y/N)")
            return "#CONFIRM"
        if response == prefix + "READY":
            return "#READY"
        raise ValueError("Invalid synchronization response.")
    raise TimeoutError("No response. Check that the matching English sketch with Y/N confirmation is uploaded.")


def calculate_checksum(samples):
    """Calculate the same FNV-1a checksum as the ESP32 to verify the received audio."""
    checksum = 2166136261
    for byte_value in samples:
        checksum = ((checksum ^ byte_value) * 16777619) & 0xFFFFFFFF
    return f"{checksum:08x}"


def receive_recording(port):
    """Receive all 80,000 samples and verify their order and checksum."""
    start_line = wait_for_signal(port, ("#CSV_BEGIN,",))
    metadata = start_line.split(",")
    if (len(metadata) != 6
            or not re.fullmatch(r"c_[0-9a-f]{16}", metadata[1])
            or metadata[2] not in ("0", "1", "2", "3")
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", metadata[3])
            or metadata[4:] != ["16000", "80000"]):
        raise ValueError("Invalid metadata. Check the sketch loaded on the ESP32.")

    identifier = metadata[1]
    total_samples = int(metadata[5])
    deadline = time.monotonic() + 120
    header = read_line(port, deadline)
    if header != CSV_HEADER:
        raise ValueError("The received CSV header is incorrect.")

    csv_lines = [header]
    pcm_samples = bytearray()
    received_samples = 0
    while True:
        line = read_line(port, deadline)
        if line.startswith("#CSV_END,"):
            end_fields = line.split(",")
            if (len(end_fields) != 3 or end_fields[1] != identifier
                    or not re.fullmatch(r"[0-9a-f]{8}", end_fields[2])
                    or received_samples != total_samples):
                raise ValueError("The recording is incomplete or has an incorrect identifier.")
            if calculate_checksum(pcm_samples) != end_fields[2]:
                raise ValueError("The received audio checksum is incorrect.")

            print("\nSaving CSV...", flush=True)

            return {
                "id": identifier,
                "class_id": int(metadata[2]),
                "csv": "\n".join(csv_lines) + "\n",
            }

        fields = next(csv.reader([line], strict=True))
        if (len(fields) != 6 or fields[:4] != metadata[1:5]
                or fields[4] != str(received_samples)):
            raise ValueError("Invalid CSV row or samples received out of order.")
        values = [int(value) for value in fields[5].split(" ")]
        if len(values) != min(128, total_samples - received_samples):
            raise ValueError("Unexpected number of samples in the CSV row.")
        try:
            pcm_samples.extend(struct.pack(f"<{len(values)}h", *values))
        except struct.error as error:
            raise ValueError("Sample outside the signed 16-bit PCM range.") from error
        received_samples += len(values)
        csv_lines.append(line)
        # Progress Bar
        percent = 100 * received_samples / total_samples
        width = 30
        filled = width * received_samples // total_samples

        bar = (
            f"\033[96m{'━' * filled}"
            f"\033[90m{'━' * (width - filled)}\033[0m"
        )

        print(
            f"\rReceiving audio  {bar}  {percent:5.1f}%",
            end="", flush=True
        )


def save_recording(recording, folder):
    """Choose the next number for the class and publish the complete CSV safely."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    prefix = CLASS_FILE_PREFIXES[recording["class_id"]]
    filename_pattern = re.compile(rf"{prefix}_([0-9]+)\.csv")
    last_number = 0
    for existing_file in folder.glob(prefix + "_*.csv"):
        match = filename_pattern.fullmatch(existing_file.name)
        if not match or not existing_file.is_file():
            continue
        last_number = max(last_number, int(match[1]))
        with existing_file.open(encoding="utf-8-sig") as file:
            file.readline()
            first_line = file.readline()
        # Reuse the saved file when the same recording is transferred again.
        if (first_line.startswith(recording["id"] + ",")
                and existing_file.read_text(encoding="utf-8-sig") == recording["csv"]):
            return existing_file

    file = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=folder,
        prefix=".recording_", suffix=".part", delete=False,
    )
    temporary_path = Path(file.name)
    try:
        with file:
            file.write(recording["csv"])
            file.flush()
            os.fsync(file.fileno())
        while True:
            last_number += 1
            destination = folder / f"{prefix}_{last_number:03d}.csv"
            try:
                if os.name == "nt":
                    # On Windows, rename rejects an existing destination.
                    os.rename(temporary_path, destination)
                else:
                    os.link(temporary_path, destination)
                return destination
            except FileExistsError:
                # Another receiver may have claimed this number in the meantime.
                continue
    finally:
        file.close()
        temporary_path.unlink(missing_ok=True)


def run_acquisition(port, folder):
    """Select a class, ask for Y/N confirmation and acknowledge the saved file."""
    os.system("cls")

    print(f"CSV folder - {folder}")
    print("Enter csv to export the last recording again, or exit to finish.")
    print("Recording length 5 seconds. Countdown 3 seconds.")
    print("Classes 0 background, 1 claps, 2 whistle, 3 table taps.")
    print("Enter a class and an optional session. Example: 1 s01.")

    state = synchronize_esp32(port)
    while True:
        if state == "#CONFIRM":
            response = input("Save this recording? (Y/N) ").strip().upper()
            if response not in ("Y", "N"):
                print("Enter Y to save or N to discard.")
                continue
            send_command(port, response)
            if response == "Y":
                try:
                    recording = receive_recording(port)
                    destination = save_recording(recording, folder)
                except (ValueError, OSError, csv.Error) as error:
                    print(f"\nReception or file writing failed - {error}")
                    state = synchronize_esp32(port)
                    continue

                os.system("cls")

                print(f"\033[32mSaved\033[0m - {destination}")
                send_command(port, "saved " + recording["id"])

                print(f"CSV folder - {folder}")
                print("Enter csv to export the last recording again, or exit to finish.")
                print("Recording length 5 seconds. Countdown 3 seconds.")
                print("Classes 0 background, 1 claps, 2 whistle, 3 table taps.")
                print("Enter a class and an optional session. Example: 1 s01.")

        else:
            command = input("Class and session - ").strip()
            if command.lower() == "exit":
                os.system("cls")
                return
            if command != "csv" and not re.fullmatch(r"[0-3]( +[A-Za-z0-9_-]{1,24})?", command):
                print("Enter 0, 1, 2 or 3 and an optional session. Example command 1 s01.")
                continue
            os.system("cls")
            send_command(port, command)
        state = wait_for_signal(port, ("#READY", "#CONFIRM"))


def main():
    ports = sorted(list_ports.comports())
    for device in ports:
        print(f"{device.device} - {device.description}")
    port_name = input(f"ESP32 port [{DEFAULT_PORT}]: ").strip() or DEFAULT_PORT
    if port_name not in [device.device for device in ports]:
        raise ValueError(f"Port {port_name} is unavailable.")

    port = serial.Serial(baudrate=BAUDRATE, timeout=0.5, write_timeout=5)
    port.dtr = False
    port.rts = False
    port.port = port_name
    try:
        port.open()
        run_acquisition(port, PROJECT_FOLDER)
    finally:
        port.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nAcquisition stopped.")
    except serial.SerialException as error:
        print(f"Serial connection failed - {error}")
        print("Check the COM port and close other applications that are using it.")
    except (OSError, ValueError, csv.Error) as error:
        print(f"Error - {error}")

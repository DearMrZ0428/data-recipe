#!/bin/bash
root_directory="/path/to/the/checkpoints"
find "$root_directory" -type d -name "checkpoint-*" -regex ".*/checkpoint-[0-9]+" | while read -r dir; do
    number=$(basename "$dir" | sed 's/^checkpoint-//')
    if ((number > 500)); then
        echo "Deleting directory: $dir"
        rm -rf "$dir"
    fi
done


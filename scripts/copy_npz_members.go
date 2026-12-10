// Copy existing ZIP members without decompressing them, substituting the members
// provided by a small replacement NPZ. The caller verifies and installs the result.
package main

import (
	"archive/zip"
	"fmt"
	"os"
)

func copyMembers(source, replacements, destination string) error {
	old, err := zip.OpenReader(source)
	if err != nil {
		return err
	}
	defer old.Close()
	patch, err := zip.OpenReader(replacements)
	if err != nil {
		return err
	}
	defer patch.Close()
	out, err := os.OpenFile(destination, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	defer out.Close()
	writer := zip.NewWriter(out)
	updated := make(map[string]bool)
	for _, file := range patch.File {
		if updated[file.Name] {
			return fmt.Errorf("duplicate replacement %s", file.Name)
		}
		updated[file.Name] = true
	}
	for _, file := range old.File {
		if !updated[file.Name] {
			if err := writer.Copy(file); err != nil {
				return err
			}
		}
	}
	for _, file := range patch.File {
		if err := writer.Copy(file); err != nil {
			return err
		}
	}
	if err := writer.Close(); err != nil {
		return err
	}
	return out.Sync()
}

func main() {
	if len(os.Args) != 4 {
		fmt.Fprintln(os.Stderr, "usage: copy_npz_members original.npz replacements.npz destination.npz")
		os.Exit(2)
	}
	if err := copyMembers(os.Args[1], os.Args[2], os.Args[3]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

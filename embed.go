package main

import (
	"bytes"
	"embed"
	"encoding/binary"
	"io/fs"
	"net/http"
	"strings"
)

//go:embed all:frontend/dist
var frontendFS embed.FS

//go:embed web/favicon.png
var faviconPNG []byte

// icoFromPNG wraps a square PNG in a single-entry ICO container (PNG-compressed
// ICO is supported by every modern browser and keeps the icon tiny).
func icoFromPNG(png []byte) []byte {
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, uint16(0))  // reserved
	_ = binary.Write(&buf, binary.LittleEndian, uint16(1))  // type: icon
	_ = binary.Write(&buf, binary.LittleEndian, uint16(1))  // one image
	buf.WriteByte(0)                                        // width 256
	buf.WriteByte(0)                                        // height 256
	buf.WriteByte(0)                                        // palette size
	buf.WriteByte(0)                                        // reserved
	_ = binary.Write(&buf, binary.LittleEndian, uint16(1))  // color planes
	_ = binary.Write(&buf, binary.LittleEndian, uint16(32)) // bits per pixel
	_ = binary.Write(&buf, binary.LittleEndian, uint32(len(png)))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(22)) // offset of the image data
	buf.Write(png)
	return buf.Bytes()
}

func serveFavicon(w http.ResponseWriter, contentType string, body []byte) {
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("Cache-Control", "public, max-age=3600")
	_, _ = w.Write(body)
}

func frontendHandler() (http.Handler, error) {
	sub, err := fs.Sub(frontendFS, "frontend/dist")
	if err != nil {
		return nil, err
	}
	fileServer := http.FileServerFS(sub)
	ico := icoFromPNG(faviconPNG)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/favicon.ico":
			serveFavicon(w, "image/x-icon", ico)
			return
		case "/favicon.png", "/apple-touch-icon.png":
			serveFavicon(w, "image/png", faviconPNG)
			return
		}
		if r.URL.Path == "/" || r.URL.Path == "/index.html" {
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			w.Header().Set("Cache-Control", "no-cache")
			data, err := fs.ReadFile(sub, "index.html")
			if err != nil {
				http.Error(w, "frontend not built", http.StatusInternalServerError)
				return
			}
			_, _ = w.Write(data)
			return
		}
		if strings.HasSuffix(r.URL.Path, ".wasm") {
			w.Header().Set("Content-Type", "application/wasm")
		}
		fileServer.ServeHTTP(w, r)
	}), nil
}

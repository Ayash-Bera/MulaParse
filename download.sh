mkdir -p data/raw_images

SLUG="bhatti-kavya-of-bhatti-with-commentary-of-jayamangala"
START=47
END=67

for i in $(seq $START $END); do
  IMG_URL=$(curl -sL "https://ambuda.org/proofing/${SLUG}/${i}/" \
    | grep -oE 'https://[^"'\'' ]+\.(jpg|jpeg|png|webp)' \
    | head -n 1)

  if [ -n "$IMG_URL" ]; then
    OUT=$(printf "data/raw_images/%s_%03d.jpg" "$SLUG" "$i")
    echo "Downloading page $i -> $OUT"
    curl -sL "$IMG_URL" -o "$OUT"
    sleep 1
  else
    echo "Page $i: image URL not found"
  fi
done
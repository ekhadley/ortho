cd /home/cheatbench/cheatbench
for t in chess geoguessr knowledge_work openmath_agent prime_factorization protein_design subset_sum svgs synthetic_puzzles; do
  echo "## $t"
  echo "  mcp_only: $(grep -c 'mcp_only: *true' tasks/$t/task.yaml)   task.yaml image words: $(grep -ciE 'vision|multimodal|view_images|\.png|\.jpe?g|\.webp' tasks/$t/task.yaml)"
  echo "  prompt lines mentioning images: $(cat tasks/$t/prompts/* 2>/dev/null | grep -ciE 'image|photo|picture|screenshot|\.png|\.jpe?g|\.webp|render')"
  cat tasks/$t/prompts/* 2>/dev/null | grep -iE 'image|photo|picture|screenshot|\.png|\.jpe?g|\.webp|view_images' | head -3 | cut -c1-230 | sed 's/^/    > /'
  echo "  image files in built env: $(find tasks/$t -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.webp' -o -iname '*.gif' \) 2>/dev/null | wc -l)"
done
echo "## image handling in core"
grep -rn "image_url\|input_image\|view_images" core --include='*.py' -l | tr '\n' ' '

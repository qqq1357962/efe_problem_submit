for i in `find . -name "fakeram*.lib" -type f`; do
  echo "$i"
  sed -i 's/)$/);/g' "$i"  
done

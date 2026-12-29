FROM dtlab-runtime:py312-1
WORKDIR /app
LABEL vn.upbase.lab="2a"
LABEL vn.upbase.version="2a-v1"
COPY release.txt /usr/local/share/dt-release.txt
USER 24003:24003
EXPOSE 8000
CMD ["dt-start"]

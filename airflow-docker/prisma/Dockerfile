FROM custom-airflow:2.8.1

WORKDIR /app

# Install prisma-client-py
RUN pip install prisma==0.14

# Copy schema.prisma
COPY prisma/schema.prisma .

# Apply schema and keep container running
CMD ["bash", "-c", "prisma db push --schema=/app/schema.prisma || echo 'Schema push failed, continuing...' && tail -f /dev/null"]